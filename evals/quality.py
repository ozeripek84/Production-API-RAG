"""Ask the running service the test questions, with the real model, and score what a reader receives.

uv run python evals/quality.py                          all questions, then all again (cache)
uv run python evals/quality.py --gate [--url URL]       every third question; exit code 1 below the floor,
                                                        or if worse than the stored answers beyond chance
uv run python evals/quality.py --name shuffled          the damaged service of broken.py
PIECE_WORDS=110 uv run python evals/quality.py --name pieces_110
"""

import argparse
import contextlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime

from common import RESULTS, ROOT, ask, get, is_correct, lines, median, p95, service, write
from rag_evalkit import gate, metrics

# The first run of the gate had 19 of 20 right and none of 6 invented. Two answers fewer and one invention are
# tolerated, because processors round differently and a small model can tip over; more than that is a regression.
AT_LEAST, AT_MOST = {"correct": 17}, {"invented": 1}


def score(row: dict, reply: dict) -> dict:
    answered = reply["status"] in ("answered", "partial")
    right = answered and is_correct(row, reply["answer"]) if row["answerable"] else not answered
    return {
        "id": row["id"],
        "answerable": row["answerable"],
        "status": reply["status"],
        "reason": reply["reason"],
        "right": right,
        "answer": reply["answer"] if answered else "",
        "usage": reply["usage"],
        "seen_ms": reply["seen_ms"],
    }


def as_run(name: str, rows: list[dict]) -> dict:
    """The rows as rag-evalkit reads them."""
    renamed = [
        {
            "id": r["id"],
            "answerable": r["answerable"],
            "answered": r["status"] == "answered",
            "correct": r["right"],
        }
        for r in rows
    ]
    return {"name": name, "set": "questions.jsonl", "rows": renamed}


def counts(rows: list[dict]) -> dict:
    counted = metrics.score(as_run("", rows)["rows"])
    return {k: counted[k] for k in ("answerable", "correct", "wrong", "not_answered", "unanswerable", "invented")}


def judge(rows: list[dict]) -> tuple[list[str], list[str]]:
    """The report of the gate, and the reasons to stop the change."""
    stored = json.loads((RESULTS / "quality.json").read_text(encoding="utf-8"))["rows"]
    return gate.judge(as_run("now", rows), AT_LEAST, AT_MOST, as_run("the stored answers", stored))


def summary(rows: list[dict], health: dict) -> dict:
    wrote = [r for r in rows if r["usage"]["tokens_out"]]
    return {
        "date": datetime.now(UTC).date().isoformat(),
        "model": health["model"],
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores",
        "pieces": health["pieces"],
        **counts(rows),
        "model_failed": sum(r["status"] in ("fallback", "partial", "error") for r in rows),
        "tokens_in_median": median([r["usage"]["tokens_in"] for r in wrote]),
        "tokens_out_median": median([r["usage"]["tokens_out"] for r in wrote]),
        "ms_sources": {"p50": median([r["seen_ms"].get("sources") for r in rows])},
        "ms_first_sentence": {"p50": median([r["seen_ms"].get("claim") for r in rows])},
        "ms_complete": {
            "p50": median([r["seen_ms"]["done"] for r in rows]),
            "p95": p95([r["seen_ms"]["done"] for r in rows]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--url", help="a service that is already running")
    parser.add_argument("--name", default="quality", help="result file; `shuffled` uses the damaged service")
    args = parser.parse_args()

    questions = lines("questions.jsonl")[:: 3 if args.gate else 1]
    factory = "broken:shuffled" if args.name == "shuffled" else "rag_api.app:create_app"
    running = contextlib.nullcontext(args.url) if args.url else service(factory, RATE_PER_MINUTE=1e6, RATE_BURST=1000)
    with running as url:
        health, rows = get(f"{url}/health"), []
        for row in questions:
            rows.append(score(row, ask(url, row["question"])))
            r = rows[-1]
            print(
                f"{r['id']} {'right' if r['right'] else 'WRONG':5} {r['status']:9} {r['seen_ms']['done']:>8} ms",
                flush=True,
            )
        result = {"summary": summary(rows, health), "rows": rows}
        if not args.gate:
            write(f"{args.name}.json", result)
        if args.name == "quality" and not args.gate:
            again = [ask(url, row["question"]) for row in questions]
            result["second_time"] = second_time(rows, again, get(f"{url}/stats"))
            write("quality.json", result)
            photograph(f"{url}/dashboard")

    s = result["summary"]
    print({k: v for k, v in s.items() if not isinstance(v, dict)})
    if args.gate:
        report, reasons = judge(rows)
        print(*report, sep="\n")
        if reasons:
            sys.exit(f"Quality gate: {'; '.join(reasons)}")


def photograph(page: str) -> None:
    """The dashboard after this run, for the README, if there is a Chrome."""
    if chrome := shutil.which("google-chrome"):
        options = ["--headless=new", "--window-size=1200,1180", "--virtual-time-budget=5000", "--hide-scrollbars"]
        subprocess.run([chrome, *options, f"--screenshot={ROOT / 'docs' / 'dashboard.png'}", page], check=True)


def second_time(rows: list[dict], again: list[dict], stats: dict) -> dict:
    """The same questions once more, and whether the dashboard agrees with what the readers saw."""
    replies = [{"status": r["status"], "usage": r["usage"]} for r in rows + again]
    outcomes = {s: sum(r["status"] == s for r in replies) for s in {r["status"] for r in replies}}
    hits = sum(r["usage"]["cache"] == "hit" for r in replies)
    return {
        "from_cache": sum(r["usage"]["cache"] == "hit" for r in again),
        "same_answer": sum(a["answer"] == r["answer"] for a, r in zip(again, rows, strict=True) if r["answer"]),
        "tokens": sum(r["usage"]["tokens_in"] + r["usage"]["tokens_out"] for r in again),
        "ms_complete": {
            "p50": median([r["seen_ms"]["done"] for r in again]),
            "p95": p95([r["seen_ms"]["done"] for r in again]),
        },
        "dashboard": {k: v for k, v in stats.items() if k not in ("latest", "quality")},
        "dashboard_agrees": stats["questions"] == len(replies)
        and stats["outcomes"] == outcomes
        and stats["cache_hit_rate"] == hits / len(replies)
        and stats["ms"]["all"]["p95"] == p95([r["usage"]["ms_total"] for r in replies]),
    }


if __name__ == "__main__":
    main()

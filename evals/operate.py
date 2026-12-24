"""How the service behaves when things go wrong: real service, real search, a stand-in for the model.

    uv run python evals/operate.py            measures and writes results/operate.json
    uv run python evals/operate.py --check    the same, and fails if a protection does not work

The stand-in answers with sentences of the first passage at 20 ms per word, so times show the service, not a model.
Each protection is also measured switched off, because a protection that changes nothing protects nothing.
"""

import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from common import EVALS, ask, free_port, get, lines, median, p95, process, service, write

QUESTIONS = [q for q in lines("questions.jsonl") if q["answerable"]]
OPEN = {"RATE_PER_MINUTE": 1e6, "RATE_BURST": 10_000}  # the rate limit has its own test
SECONDS = 3  # what a hanging model may cost
NEVER = 1_000_000


class StandIn:
    def __init__(self, url: str):
        self.url = url
        self.env = {"LLM_PROVIDER": "openai", "LLM_MODEL": "stand-in", "OPENAI_BASE_URL": f"{url}/v1"}
        self.env |= {"OPENAI_API_KEY": "none"}

    def mode(self, name: str) -> None:
        urllib.request.urlopen(urllib.request.Request(f"{self.url}/mode/{name}", method="POST")).close()

    def calls(self) -> int:
        return get(f"{self.url}/calls")


def outcome(replies: list[dict], url: str) -> dict:
    """What the readers got. `http_errors` counts every reply that is neither an answer nor a polite refusal."""
    stats = get(f"{url}/stats")
    ok = [r for r in replies if r["http"] == 200]
    found = {s: sum(r["status"] == s for r in ok) for s in sorted({r["status"] for r in ok})}
    times = [r["seen_ms"]["done"] for r in ok]
    return {
        "asked": len(replies),
        **found,
        "refused_429": sum(r["http"] == 429 for r in replies),
        "http_errors": sum(r["http"] not in (200, 429) for r in replies) + found.get("error", 0),
        "ms_p50": median(times),
        "ms_p95": p95(times),
        "traces": stats["questions"] + stats["rejected"],  # all since the start of the service
    }


def one_by_one(url: str, questions: list[dict]) -> list[dict]:
    return [ask(url, q["question"]) for q in questions]


def together(url: str, texts: list[str]) -> list[dict]:
    with ThreadPoolExecutor(len(texts)) as pool:
        return list(pool.map(lambda text: ask(url, text), texts))


def cache(model: StandIn, **env) -> dict:
    model.mode("ok")
    with service(**model.env, **OPEN, **env) as url:
        before, first = model.calls(), one_by_one(url, QUESTIONS[:20])
        middle, second = model.calls(), one_by_one(url, QUESTIONS[:20])
        return {
            "first_time": outcome(first, url) | {"model_calls": middle - before},
            "second_time": outcome(second, url) | {"model_calls": model.calls() - middle},
        }


def outage(model: StandIn, mode: str, questions: list[dict], **env) -> dict:
    limit = {"MODEL_SECONDS": SECONDS} if mode == "hang" else {}
    with service(**model.env, **OPEN, **limit, **env) as url:
        model.mode(mode)
        before, started = model.calls(), time.monotonic()
        replies = one_by_one(url, questions)
        result = outcome(replies, url) | {
            "seconds_for_all": round(time.monotonic() - started, 1),
            "model_calls": model.calls() - before,
        }
        if mode in ("error", "hang"):
            result["right_passage_shown"] = sum(
                any(e["text"] in " ".join(q_["quotes"][0].split()) for q_ in r["claims"] for e in q["evidence"])
                for q, r in zip(questions, replies, strict=True)
            )
        model.mode("ok")
        return result


def recovery(model: StandIn) -> dict:
    with service(**model.env, **OPEN, PAUSE_SECONDS=3) as url:
        model.mode("error")
        one_by_one(url, QUESTIONS[:3])
        paused = get(f"{url}/health")["model_state"]
        model.mode("ok")
        started = time.monotonic()
        while ask(url, QUESTIONS[5]["question"])["status"] != "answered":
            time.sleep(0.1)
        return {"state_after_3_failures": paused, "seconds_until_answers": round(time.monotonic() - started, 1)}


def burst(model: StandIn, equal: bool) -> dict:
    texts = [QUESTIONS[0]["question"]] * 20 if equal else [q["question"] for q in QUESTIONS[:20]]
    with service(**model.env, **OPEN) as url:
        before = model.calls()
        return outcome(together(url, texts), url) | {"model_calls": model.calls() - before}


def rate_limit(model: StandIn, **env) -> dict:
    with service(**model.env, **env) as url:
        ask(url, QUESTIONS[0]["question"])
        replies = together(url, [QUESTIONS[0]["question"]] * 50)
        waits = [int(r["retry_after"]) for r in replies if r["http"] == 429]
        return outcome(replies, url) | {"retry_after_seconds": max(waits, default=None)}


def main() -> None:
    port = free_port()
    command = [sys.executable, str(EVALS / "standin.py"), str(port), "0.02"]
    with process(command, f"http://127.0.0.1:{port}/calls"):
        model = StandIn(f"http://127.0.0.1:{port}")
        r = {
            "questions": len(QUESTIONS),
            "model_seconds": SECONDS,
            "cache_on": cache(model),
            "cache_off": cache(model, ANSWER_HOURS=1e-9),
            "model_down": outage(model, "error", QUESTIONS),
            "model_hangs": outage(model, "hang", QUESTIONS[:12]),
            "model_hangs_without_pause": outage(model, "hang", QUESTIONS[:12], FAILURES_TO_PAUSE=NEVER),
            "stream_cut": outage(model, "cut", QUESTIONS[:12], FAILURES_TO_PAUSE=NEVER),
            "invented_amount": outage(model, "invent", QUESTIONS[:12]),
            "recovery": recovery(model),
            "burst_of_different": burst(model, equal=False),
            "burst_of_equal": burst(model, equal=True),
            "rate_limit": rate_limit(model),
            "rate_limit_off": rate_limit(model, **OPEN),
        }
    for name, value in r.items():
        print(f"{name:26}{value}")
    if "--check" not in sys.argv:
        return write("operate.json", r)

    everything = [v for v in r.values() if isinstance(v, dict) and "asked" in v]
    checks = {
        "no reader sees a server error": all(v["http_errors"] == 0 for v in everything),
        "a repeated question costs no model call": r["cache_on"]["second_time"]["model_calls"] == 0,
        "... and does without the cache": r["cache_off"]["second_time"]["model_calls"] > 0,
        "without a model every reader gets a passage": r["model_down"].get("fallback") == len(QUESTIONS),
        "a hanging model is asked 3 times, not 12": r["model_hangs"]["model_calls"] == 3
        and r["model_hangs_without_pause"]["model_calls"] == 12,
        "an invented amount is never shown": "answered" not in r["invented_amount"],
        "equal questions share one call": r["burst_of_equal"]["model_calls"] == 1,
        "every reply of a burst has its trace": r["burst_of_different"]["traces"] == 20
        and r["rate_limit"]["traces"] == r["rate_limit_off"]["traces"] == 51,
        "the rate limit refuses": r["rate_limit"]["refused_429"] > 0 == r["rate_limit_off"]["refused_429"],
    }
    for name, passed in checks.items():
        print("ok    " if passed else "FAILED", name)
    sys.exit(not all(checks.values()))


if __name__ == "__main__":
    main()

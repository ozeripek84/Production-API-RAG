"""README.md = README.template.md + numbers from evals/results/*.json. No result is typed by hand.

{{operate.model_down.asked}} is replaced by the value at that path. Styles: `|s` milliseconds as seconds.
`--check` fails when README.md does not match the result files.
"""

import json
import re
import sys

from common import EVALS, RESULTS, ROOT

TEMPLATE, README = EVALS / "README.template.md", ROOT / "README.md"


def render(template: str, results: dict) -> str:
    def value(match: re.Match) -> str:
        path, _, style = match[1].partition("|")
        found = results
        for key in path.split("."):
            found = found.get(key, 0) if key in ("fallback", "partial", "answered") else found[key]
        return f"{found / 1000:.1f} s" if style == "s" else str(found)

    return re.sub(r"\{\{(.+?)\}\}", value, template)


def main() -> None:
    results = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in RESULTS.glob("*.json")}
    earlier = {row["id"]: row["right"] for row in results["quality_earlier"]["rows"]}
    changed = sum(row["right"] != earlier[row["id"]] for row in results["quality"]["rows"])
    results["two_runs"] = {"questions": len(earlier), "changed": changed}
    text = render(TEMPLATE.read_text(encoding="utf-8"), results)
    if "--check" not in sys.argv:
        README.write_text(text, encoding="utf-8")
    elif README.read_text(encoding="utf-8") != text:
        sys.exit("README.md does not match the results: run `uv run python evals/render_readme.py`")


if __name__ == "__main__":
    main()

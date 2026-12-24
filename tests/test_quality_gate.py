import json

import pytest
import quality


def rows(name: str) -> list[dict]:
    return json.loads((quality.RESULTS / f"{name}.json").read_text(encoding="utf-8"))["rows"]


@pytest.mark.parametrize("name", ["quality", "quality_earlier", "pieces_110", "pieces_440", "shuffled"])
def test_rag_evalkit_counts_the_published_numbers(name):
    published = json.loads((quality.RESULTS / f"{name}.json").read_text(encoding="utf-8"))["summary"]
    counted = quality.counts(rows(name))
    assert counted == {k: published[k] for k in counted}


def test_the_gate_lets_another_run_of_the_same_model_pass():
    assert quality.judge(rows("quality_earlier")[::3])[1] == []


def test_the_gate_stops_the_damaged_service():
    few_right, worse = quality.judge(rows("shuffled")[::3])[1]
    assert few_right.startswith("correct is ")
    assert worse.startswith("worse than the stored answers")

"""The format of the local model, read piece by piece."""

from rag_api.config import Settings
from rag_api.models import Draft, LocalOcc

WRITTEN = (
    "The question asks for a fee.<|query_analysis_end|>\n<|reasoning_start|>Source <|source_id|>2 states it."
    "<|reasoning_end|>\n<|status_start|>ANSWERABLE<|status_end|>\n<|answer_start|>\nThe fee is £819. It is paid online."
)


def read(written: str) -> Draft:
    draft = Draft(written=written)
    LocalOcc(Settings()).read(draft)
    return draft


def test_only_the_answer_section_is_the_answer():
    draft = read(WRITTEN)
    assert draft.answer.strip() == "The fee is £819. It is paid online." and draft.cited == [2] and not draft.abstained
    assert read(WRITTEN[:150]).answer == ""


def test_a_server_that_leaves_out_the_marks():
    written = "Source 2 states it.\n\nANSWERABLE\n\nThe fee is £819."
    assert read(written).answer.strip() == "The fee is £819."
    assert read(written[:25]).answer == ""
    assert read(written.replace("ANSWERABLE", "UNANSWERABLE")).abstained


def test_the_model_can_abstain_or_never_come_to_an_answer():
    assert read(WRITTEN.replace("ANSWERABLE", "UNANSWERABLE")).abstained
    looping = read("The question asks asks asks asks")
    LocalOcc(Settings()).check("length", looping)
    assert looping.abstained

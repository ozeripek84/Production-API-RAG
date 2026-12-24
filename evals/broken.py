"""The service, damaged on purpose. A quality check that still passes with this checks nothing."""

from common import lines

from rag_api import search
from rag_api.app import create_app

QUESTIONS = [q["question"] for q in lines("questions.jsonl")]


def shuffled():
    """Every question gets the passages that belong to the question half the list away.

    Not to the one before it: neighbours in the list are about the same page, and 19 of 58 stayed right.
    """

    class Shuffled(search.Search):
        def __call__(self, question):
            return super().__call__(QUESTIONS[(QUESTIONS.index(question) + len(QUESTIONS) // 2) % len(QUESTIONS)])

    search.Search = Shuffled
    return create_app()

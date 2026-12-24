"""The service, damaged on purpose. A quality check that still passes with this checks nothing."""

from rag_api import search
from rag_api.app import create_app


def shuffled():
    """Every question gets the passages that were found for the question before it."""
    settings_app = create_app()  # reads the same settings as the real service

    class Shuffled(search.Search):
        previous = "What are the opening hours?"

        def __call__(self, question):
            question, self.previous = self.previous, question
            return super().__call__(question)

    search.Search = Shuffled
    return settings_app

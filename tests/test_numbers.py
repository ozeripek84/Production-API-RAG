import pytest

from rag_api.numbers import canonical, values


@pytest.mark.parametrize(
    ("written", "value"),
    [
        ("5.942,00", "5942"),
        ("5,942", "5942"),
        ("41,700", "41700"),
        ("81 851", "81851"),
        ("1.6", "1.6"),
        ("76.50", "76.5"),
        ("90", "90"),
    ],
)
def test_notations_of_one_amount_are_equal(written, value):
    assert canonical(written) == value


def test_different_amounts_stay_different():
    assert values("€4.357,00") != values("€5.942,00")


def test_number_words_count():
    assert values("you have three months") == {"3"}


def test_garbled_amount_matches_nothing():
    """The model once wrote `€5.080,000` for `€5.080,00`: a reader could take it for five million."""
    assert values("€5.080,000") != values("€5.080,00")

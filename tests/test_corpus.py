from rag_api.config import Settings
from rag_api.corpus import PIECE_WORDS, load, pack, words


def test_exception_stays_with_its_rule():
    rule = "You must show savings. " + "word " * 150
    exception = "Unless your employer covers your costs. " + "word " * 40
    other = "Something else entirely. " + "word " * 150
    pieces = pack([rule.strip(), exception.strip(), other.strip()])
    assert len(pieces) == 2
    assert "must show savings" in pieces[0] and "Unless your employer" in pieces[0]


def test_every_slice_of_a_long_list_repeats_its_lead_in():
    items = "\n".join(f"- item {i} " + "word " * 30 for i in range(20))
    pieces = pack(["You cannot switch if you are:", items])
    assert len(pieces) > 1
    assert all(p.startswith("You cannot switch if you are:") for p in pieces)


def test_real_corpus_is_dated_and_fits_the_models():
    chunks = load(Settings().corpus)
    assert len({c.doc_id for c in chunks}) == 23
    assert all(c.retrieved.startswith("20") and c.url.startswith("https://") and c.licence for c in chunks)
    assert max(words(c.text) for c in chunks) <= PIECE_WORDS + 60  # a repeated lead-in may add a little


def test_piece_size_is_a_setting():
    sizes = {limit: len(load(Settings().corpus, limit)) for limit in (110, 220, 440)}
    assert sizes[110] > sizes[220] > sizes[440]

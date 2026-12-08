import numpy as np
import pytest

from mentor.search import VectorIndex, fts_query, fuse, rank_notes
from mentor.store import Store


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def test_fts_query_quotes_words_and_drops_stopwords():
    assert fts_query("How do I stop delaying the gym?") == '"stop" OR "delaying" OR "gym"'


def test_fts_query_none_for_empty():
    assert fts_query("?? a an") is None


@pytest.mark.parametrize("text", ['"', '*', 'NEAR(a b)', 'gym -work', 'a:b', 'AND OR NOT', '((', "it's gym's"])
def test_fts_query_neutralises_syntax(store, text):
    store.add_note("fact", "I skip the gym at work")
    q = fts_query(text)
    if q is not None:
        store.fts_search(q)  # must not raise


def _unit(*v):
    return np.array(v, np.float32)


def test_vector_index_search_and_remove():
    idx = VectorIndex()
    idx.add(1, _unit(1, 0, 0))
    idx.add(2, _unit(0.8, 0.6, 0))
    idx.add(3, _unit(0, 0, 1))
    assert [i for i, _ in idx.search(_unit(1, 0, 0), k=3)] == [1, 2, 3]
    idx.remove(1)
    assert len(idx) == 2 and 1 not in [i for i, _ in idx.search(_unit(1, 0, 0))]
    assert idx.most_similar(_unit(0, 0, 2))[0] == 3


def test_empty_index_is_safe():
    idx = VectorIndex()
    assert idx.search(_unit(1, 0)) == [] and idx.most_similar(_unit(1, 0)) is None


def test_index_loads_from_store(store):
    a = store.add_note("fact", "x", embedding=_unit(1, 0))
    store.add_note("fact", "no vector")
    idx = VectorIndex()
    idx.load(store)
    assert len(idx) == 1 and idx.most_similar(_unit(1, 0))[0] == a


def test_fuse_rewards_agreement():
    scores = fuse([[10, 20], [30, 20]])
    assert scores[20] > scores[10] and scores[20] > scores[30]


def test_rank_notes_word_only_when_no_vector(store):
    hit = store.add_note("fact", "Skips the gym on Mondays")
    store.add_note("fact", "Likes coffee")
    result = rank_notes(store, VectorIndex(), "Why do I skip the gym?", None)
    assert [n.id for n in result] == [hit]
    assert store.get_note(hit).use_count == 1


def test_rank_notes_uses_meaning_search(store):
    idx = VectorIndex()
    a = store.add_note("fact", "Delays exercise every week", embedding=_unit(1, 0))
    idx.add(a, _unit(1, 0))
    b = store.add_note("fact", "Enjoys cooking", embedding=_unit(0, 1))
    idx.add(b, _unit(0, 1))
    result = rank_notes(store, idx, "procrastinating workouts", _unit(1, 0.1), limit=1)
    assert [n.id for n in result] == [a]


def test_rank_notes_importance_breaks_ties(store):
    low = store.add_note("fact", "gym plan one", importance=2)
    high = store.add_note("fact", "gym plan two", importance=5)
    result = rank_notes(store, VectorIndex(), "gym plan", None)
    assert [n.id for n in result][0] == high and low in [n.id for n in result]


def test_word_search_matches_word_forms(store):
    hit = store.add_note("fact", "Keeps delaying the gym")
    assert store.fts_search(fts_query("I delay workouts")) == [hit]

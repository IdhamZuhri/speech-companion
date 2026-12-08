import numpy as np
import pytest

from mentor.store import PROFILE_KEYS, Store


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def test_new_store_has_schema_version_and_empty_profile(store):
    assert store.get_meta("schema_version") == "1"
    assert store.get_profile() == {k: "" for k in PROFILE_KEYS}


def test_profile_round_trip_ignores_unknown_keys(store):
    store.set_profile({"name": "Idham", "hack": "x"})
    profile = store.get_profile()
    assert profile["name"] == "Idham"
    assert "hack" not in profile


def test_reopening_file_keeps_data(tmp_path):
    path = tmp_path / "sub" / "mentor.db"
    s = Store(path)
    note_id = s.add_note("fact", "Works as an engineer")
    s.close()
    s = Store(path)
    assert s.get_note(note_id).text == "Works as an engineer"
    assert s.get_meta("schema_version") == "1"
    s.close()


def test_fts_finds_note_and_respects_delete_and_archive(store):
    a = store.add_note("fact", "I delay going to the gym")
    b = store.add_note("fact", "Gym membership is paid until June")
    assert set(store.fts_search('"gym"')) == {a, b}
    store.update_note(a, archived=True)
    assert store.fts_search('"gym"') == [b]
    assert store.delete_note(b) is True
    assert store.fts_search('"gym"') == []
    assert store.delete_note(b) is False


def test_embeddings_round_trip(store):
    note_id = store.add_note("fact", "x", embedding=np.array([3, 4], np.float32))
    ids, matrix = store.all_embeddings()
    assert ids == [note_id]
    assert np.allclose(matrix[0], [0.6, 0.8])
    assert store.notes_missing_embedding() == []
    other = store.add_note("fact", "y")
    assert [n.id for n in store.notes_missing_embedding()] == [other]


def test_empty_embeddings_shape(store):
    ids, matrix = store.all_embeddings()
    assert ids == [] and matrix.shape[0] == 0


def test_growth_status_validated_and_active_order(store):
    with pytest.raises(ValueError):
        store.add_growth("health", "Skips gym", status="bad")
    low = store.add_growth("health", "Skips gym")
    high = store.add_growth("career", "Avoids hard tasks")
    done = store.add_growth("english", "Tense mistakes", status="resolved")
    store.update_growth(high, evidence_count=4)
    assert [g["id"] for g in store.active_growth()] == [high, low]
    assert done in [g["id"] for g in store.list_growth()]
    with pytest.raises(ValueError):
        store.update_growth(low, status="great")


def test_commitment_close_stamps_closed_at(store):
    c = store.add_commitment("Gym three times", due="2026-12-15")
    assert store.update_commitment(c, status="done") is True
    item = store.list_commitments()[0]
    assert item["status"] == "done" and item["closed_at"]
    assert store.list_commitments("open") == []
    assert store.update_commitment(999, status="done") is False


def test_pending_sessions_needs_two_user_turns_and_end(store):
    short = store.start_session()
    store.add_message(short, "user", "hi")
    store.end_session(short)
    open_one = store.start_session()
    store.add_message(open_one, "user", "a")
    store.add_message(open_one, "user", "b")
    full = store.start_session()
    store.add_message(full, "user", "a")
    store.add_message(full, "assistant", "reply")
    store.add_message(full, "user", "b")
    store.end_session(full)
    assert store.pending_sessions() == [full]
    assert store.session_messages(full)[1] == {"role": "assistant", "content": "reply"}
    for _ in range(3):
        store.record_attempt(full)
    assert store.pending_sessions() == []


def test_mark_processed_removes_from_pending(store):
    s = store.start_session()
    store.add_message(s, "user", "a")
    store.add_message(s, "user", "b")
    store.end_session(s)
    store.mark_processed(s)
    assert store.pending_sessions() == []

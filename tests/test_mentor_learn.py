from datetime import datetime, timedelta

import numpy as np
import pytest

from llm import CHECK_IN, LLMError
from mentor.learn import (EXTRACTION_SCHEMA, Extraction, backfill_embeddings, consolidate, extraction_messages,
                          process_session, validate_extraction)
from mentor.search import VectorIndex
from mentor.store import Store


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


async def no_embed(texts, kind):
    return None


async def same_embed(texts, kind):
    return np.ones((len(texts), 4), np.float32)


def fake_llm(result):
    calls = []

    async def complete_json(messages, schema):
        calls.append((messages, schema))
        if isinstance(result, Exception):
            raise result
        return result

    complete_json.calls = calls
    return complete_json


def session_with(store, *user_lines):
    s = store.start_session()
    for line in user_lines:
        store.add_message(s, "user", line)
        store.add_message(s, "assistant", "ok")
    store.end_session(s)
    return s


def test_schema_has_required_keys():
    assert set(EXTRACTION_SCHEMA["required"]) == {"summary", "facts", "growth", "commitments_new",
                                                  "commitments_closed"}


def test_validate_drops_bad_items():
    raw = {
        "summary": "s" * 900,
        "facts": [{"text": f"fact {i}", "importance": 9} for i in range(8)] + [{"text": "  "}, "junk"],
        "growth": [{"id": 77, "area": "x", "title": "unknown id", "detail": "", "status": "noticed"},
                   {"id": None, "area": "health", "title": "Skips gym", "detail": "", "status": "great"},
                   {"id": 1, "area": "health", "title": "Skips gym", "detail": "again", "status": "noticed"}],
        "commitments_new": "not a list",
        "commitments_closed": [{"id": 5, "status": "done"}, {"id": 2, "status": "maybe"}, {"id": 2, "status": "done"}],
    }
    ex = validate_extraction(raw, growth_ids={1}, commitment_ids={2})
    assert len(ex.summary) == 600
    assert len(ex.facts) == 5 and all(imp == 5 for _, imp in ex.facts)
    assert [g["id"] for g in ex.growth] == [1]
    assert ex.commitments_new == []
    assert ex.commitments_closed == [(2, "done")]


def test_validate_garbage_returns_empty():
    assert validate_extraction("nope", set(), set()) == Extraction("", [], [], [], [])


def test_check_in_not_in_transcript():
    msgs = extraction_messages([{"role": "user", "content": CHECK_IN}, {"role": "assistant", "content": "Hi"},
                                {"role": "user", "content": "I skipped the gym"}], [], [])
    text = msgs[-1]["content"]
    assert CHECK_IN not in text and "User: I skipped the gym" in text and "Mentor: Hi" in text


async def test_process_session_writes_memory(store):
    s = session_with(store, "I want to get fit", "I'll go to the gym 3 times next week")
    llm = fake_llm({"summary": "Talked about fitness.",
                    "facts": [{"text": "Wants to get fit", "importance": 4},
                              {"text": "Works long hours", "importance": 3}],
                    "growth": [{"id": None, "area": "health", "title": "Skips gym", "detail": "", "status": "noticed"}],
                    "commitments_new": [{"text": "Gym 3 times next week", "due": None}],
                    "commitments_closed": []})
    assert await process_session(store, VectorIndex(), s, llm, no_embed) is True
    assert len(store.list_notes("session")) == 1 and len(store.list_notes("fact")) == 2
    assert [g["title"] for g in store.list_growth()] == ["Skips gym"]
    assert [c["text"] for c in store.list_commitments("open")] == ["Gym 3 times next week"]
    assert store.pending_sessions() == []
    assert llm.calls[0][1] == EXTRACTION_SCHEMA


async def test_existing_growth_updated_not_duplicated(store):
    g = store.add_growth("health", "Skips gym")
    s = session_with(store, "a", "b")
    llm = fake_llm({"summary": "x", "facts": [], "commitments_new": [], "commitments_closed": [],
                    "growth": [{"id": g, "area": "health", "title": "Skips gym", "detail": "Again", "status": "noticed"}]})
    await process_session(store, VectorIndex(), s, llm, no_embed)
    rows = store.list_growth()
    assert len(rows) == 1 and rows[0]["evidence_count"] == 2 and rows[0]["detail"] == "Again"


async def test_commitment_closed(store):
    c = store.add_commitment("Gym 3 times")
    s = session_with(store, "a", "b")
    llm = fake_llm({"summary": "x", "facts": [], "growth": [], "commitments_new": [],
                    "commitments_closed": [{"id": c, "status": "done"}]})
    await process_session(store, VectorIndex(), s, llm, no_embed)
    assert store.list_commitments("done")[0]["id"] == c


async def test_duplicate_fact_bumps_existing(store):
    idx = VectorIndex()
    old = store.add_note("fact", "Wants to get fit", importance=2, embedding=np.ones(4))
    idx.add(old, np.ones(4))
    s = session_with(store, "a", "b")
    llm = fake_llm({"summary": "x", "growth": [], "commitments_new": [], "commitments_closed": [],
                    "facts": [{"text": "Is trying to become fit", "importance": 4}]})
    await process_session(store, idx, s, llm, same_embed)
    facts = store.list_notes("fact")
    assert len(facts) == 1 and facts[0].importance == 4 and facts[0].use_count == 1


async def test_duplicate_fact_text_match_without_embeddings(store):
    store.add_note("fact", "Wants to  get fit")
    s = session_with(store, "a", "b")
    llm = fake_llm({"summary": "x", "growth": [], "commitments_new": [], "commitments_closed": [],
                    "facts": [{"text": "wants to get fit", "importance": 3}]})
    await process_session(store, VectorIndex(), s, llm, no_embed)
    assert len(store.list_notes("fact")) == 1


async def test_new_notes_get_embeddings_and_index(store):
    idx = VectorIndex()
    s = session_with(store, "a", "b")
    llm = fake_llm({"summary": "x", "growth": [], "commitments_new": [], "commitments_closed": [],
                    "facts": [{"text": "Likes chess", "importance": 3}]})

    async def two_dirs(texts, kind):
        return np.eye(4, dtype=np.float32)[: len(texts)]

    await process_session(store, idx, s, llm, two_dirs)
    assert len(idx) == 2 and store.notes_missing_embedding() == []


async def test_llm_failure_leaves_session_pending(store):
    s = session_with(store, "a", "b")
    assert await process_session(store, VectorIndex(), s, fake_llm(LLMError("bad json")), no_embed) is False
    assert store.pending_sessions() == [s]
    assert store.record_attempt(s) == 2  # one attempt was recorded by process_session


async def test_backfill_embeddings(store):
    a = store.add_note("fact", "x")
    idx = VectorIndex()
    assert await backfill_embeddings(store, idx, same_embed) == 1
    assert store.notes_missing_embedding() == [] and idx.most_similar(np.ones(4))[0] == a
    assert await backfill_embeddings(store, VectorIndex(), no_embed) == 0


async def test_consolidate_rolls_up_old_months(store):
    old = (datetime.now() - timedelta(days=40)).isoformat(timespec="seconds")
    ids = [store.add_note("session", f"Session {i}") for i in range(3)]
    store.db.execute(f"UPDATE notes SET created_at=? WHERE id IN ({','.join('?' * 3)})", (old, *ids))
    store.add_note("session", "Recent session")
    idx = VectorIndex()
    llm = fake_llm({"summary": "A month of gym talk."})
    assert await consolidate(store, idx, llm, no_embed, datetime.now()) == 1
    periods = store.list_notes("period")
    assert [p.text for p in periods] == [f"{old[:7]}: A month of gym talk."]
    assert [n.text for n in store.list_notes("session")] == ["Recent session"]
    assert all(store.get_note(i).archived for i in ids)
    assert await consolidate(store, idx, llm, no_embed, datetime.now()) == 0


# ---------- final review fixes ----------

def test_validate_strips_status_suffix_from_titles():
    raw = {"summary": "", "facts": [], "commitments_new": [], "commitments_closed": [],
           "growth": [{"id": None, "area": "health", "title": "Puts off the gym (noticed)", "detail": "",
                       "status": "noticed"},
                      {"id": None, "area": "career", "title": "Avoids feedback (Improving) ", "detail": "",
                       "status": "improving"}]}
    ex = validate_extraction(raw, set(), set())
    assert [g["title"] for g in ex.growth] == ["Puts off the gym", "Avoids feedback"]


def test_extraction_lists_growth_without_status_after_title():
    msgs = extraction_messages([], [{"id": 3, "area": "health", "title": "Puts off the gym", "status": "noticed"}], [])
    assert "Puts off the gym (noticed)" not in msgs[-1]["content"]
    assert "id 3" in msgs[-1]["content"] and "title: Puts off the gym" in msgs[-1]["content"]


async def test_growth_deleted_during_learning_is_skipped(store):
    g = store.add_growth("health", "Skips gym")
    s = session_with(store, "a", "b")

    async def llm(messages, schema):
        store.delete_growth(g)  # the user deletes it in the Memory panel meanwhile
        return {"summary": "x", "facts": [{"text": "Likes chess", "importance": 3}], "commitments_closed": [],
                "commitments_new": [{"text": "Play chess", "due": None}],
                "growth": [{"id": g, "area": "health", "title": "Skips gym", "detail": "", "status": "noticed"}]}

    assert await process_session(store, VectorIndex(), s, llm, no_embed) is True
    assert len(store.list_notes("fact")) == 1 and store.list_growth() == []


async def test_apply_is_all_or_nothing(store, monkeypatch):
    s = session_with(store, "a", "b")
    llm = fake_llm({"summary": "x", "facts": [{"text": "Likes chess", "importance": 3}], "growth": [],
                    "commitments_new": [{"text": "Play chess", "due": None}], "commitments_closed": []})

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(store, "add_commitment", boom)
    with pytest.raises(RuntimeError):
        await process_session(store, VectorIndex(), s, llm, no_embed)
    assert store.list_notes() == [] and store.pending_sessions() == [s]


async def test_ollama_unreachable_does_not_use_up_attempts(store):
    from llm import OllamaUnavailable
    s = session_with(store, "a", "b")
    for _ in range(5):
        assert await process_session(store, VectorIndex(), s, fake_llm(OllamaUnavailable("down")), no_embed) is False
    assert store.pending_sessions() == [s]


def test_extraction_prompt_keeps_repeated_promises_open():
    from mentor.learn import EXTRACTION_PROMPT
    assert "Missing a deadline or promising it again is not dropping it" in EXTRACTION_PROMPT

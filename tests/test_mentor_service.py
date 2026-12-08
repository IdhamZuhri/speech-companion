import numpy as np
import pytest

from llm import CHECK_IN
from mentor.search import VectorIndex
from mentor.service import MentorService
from mentor.store import Store


async def no_embed(texts, kind):
    return None


def make_service(extraction=None, embed=no_embed, idle_seconds=600):
    store = Store(":memory:")
    calls = []

    async def complete_json(messages, schema):
        calls.append(messages)
        return extraction or {"summary": "Talked.", "facts": [], "growth": [], "commitments_new": [],
                              "commitments_closed": []}

    svc = MentorService(store, VectorIndex(), complete_json, embed, idle_seconds=idle_seconds, quiet_seconds=0)
    svc.llm_calls = calls
    return svc


def user(text):
    return {"role": "user", "content": text}


@pytest.fixture
def svc():
    s = make_service()
    yield s
    s.store.close()


async def test_two_connections_get_separate_sessions(svc):
    await svc.prepare_turn("a", [user("hello")])
    await svc.prepare_turn("b", [user("hi")])
    sa, sb = svc.sessions["a"]["id"], svc.sessions["b"]["id"]
    assert sa != sb
    svc.end("a")
    assert "a" not in svc.sessions and "b" in svc.sessions
    ended = {r[0] for r in svc.store.db.execute("SELECT id FROM sessions WHERE ended_at IS NOT NULL")}
    assert ended == {sa}


async def test_prepare_turn_records_user_and_reply(svc):
    msgs = await svc.prepare_turn("a", [user("I keep skipping the gym")])
    assert msgs[0]["role"] == "system" and msgs[-1]["content"].endswith("I keep skipping the gym")
    svc.record_reply("a", "Let's fix that.")
    sid = svc.sessions["a"]["id"]
    assert svc.store.session_messages(sid) == [user("I keep skipping the gym"),
                                               {"role": "assistant", "content": "Let's fix that."}]


async def test_record_reply_without_session_is_ignored(svc):
    svc.record_reply("nobody", "text")  # must not raise


async def test_prepare_turn_retrieves_memory_word_only(svc):
    svc.store.add_note("fact", "Gym membership paid until June")
    msgs = await svc.prepare_turn("a", [user("Should I cancel the gym?")])
    assert msgs[-1]["content"].startswith("Relevant memory:\n- Gym membership paid until June")


async def test_prepare_turn_uses_meaning_search_when_available():
    async def embed(texts, kind):
        return np.ones((len(texts), 3), np.float32)

    svc = make_service(embed=embed)
    note = svc.store.add_note("fact", "Training for a marathon", embedding=np.ones(3))
    svc.index.add(note, np.ones(3))
    msgs = await svc.prepare_turn("a", [user("What about running?")])
    assert "Training for a marathon" in msgs[-1]["content"]


async def test_check_in_skips_retrieval(svc):
    svc.store.add_note("fact", "Greets people warmly")
    msgs = await svc.prepare_turn("a", [user(CHECK_IN)])
    assert msgs[-1]["content"] == CHECK_IN


async def test_system_prompt_stable_within_session(svc):
    first = await svc.prepare_turn("a", [user("one")])
    svc.store.add_growth("health", "Skips gym")
    second = await svc.prepare_turn("a", [user("one"), {"role": "assistant", "content": "ok"}, user("two")])
    assert first[0] == second[0]
    svc.end("a")
    third = await svc.prepare_turn("a", [user("three")])
    assert "Skips gym" in third[0]["content"]


async def two_turn_session(svc, conn="a"):
    await svc.prepare_turn(conn, [user("one")])
    svc.record_reply(conn, "ok")
    await svc.prepare_turn(conn, [user("one"), {"role": "assistant", "content": "ok"}, user("two")])
    sid = svc.sessions[conn]["id"]
    svc.end(conn)
    return sid


async def test_worker_waits_while_busy(svc):
    sid = await two_turn_session(svc)
    svc.reply_started()
    await svc.run_once()
    assert svc.store.pending_sessions() == [sid] and svc.llm_calls == []
    svc.reply_finished()
    await svc.run_once()
    assert svc.store.pending_sessions() == [] and len(svc.llm_calls) >= 1


async def test_idle_sessions_are_ended_by_worker():
    svc = make_service(idle_seconds=0)
    await svc.prepare_turn("a", [user("one")])
    await svc.run_once()
    assert "a" not in svc.sessions


async def test_worker_survives_errors(svc):
    await two_turn_session(svc)

    async def broken(messages, schema):
        raise RuntimeError("boom")

    svc.complete_json = broken
    await svc.run_once()  # must not raise


async def test_start_and_stop(svc):
    await svc.start()
    await svc.stop()


# ---------- final review fixes ----------
import asyncio

from mentor.service import create_service


async def test_learning_waits_for_a_quiet_period():
    svc = make_service()
    svc.quiet_seconds = 60
    sid = await two_turn_session(svc)
    svc.reply_started()
    svc.reply_finished()
    await svc.run_once()
    assert svc.store.pending_sessions() == [sid] and svc.llm_calls == []


async def test_reply_cancels_running_extraction_without_using_an_attempt():
    svc = make_service()
    started, never = asyncio.Event(), asyncio.Event()

    async def slow(messages, schema):
        started.set()
        await never.wait()

    svc.complete_json = slow
    sid = await two_turn_session(svc)
    job = asyncio.create_task(svc.run_once())
    await started.wait()
    svc.reply_started()
    await asyncio.wait_for(job, 2)
    assert svc.store.pending_sessions() == [sid]
    assert svc.store.record_attempt(sid) == 1  # the interrupted try was not counted
    svc.store.close()


async def test_start_closes_sessions_left_open_by_a_crash():
    svc = make_service()
    s = svc.store.start_session()
    svc.store.add_message(s, "user", "a")
    svc.store.add_message(s, "user", "b")
    await svc.start()
    await svc.stop()
    assert svc.store.pending_sessions() == [s]
    svc.store.close()


def test_create_service_returns_none_for_a_broken_database(tmp_path):
    bad = tmp_path / "mentor.db"
    bad.write_bytes(b"this is not a database" * 100)
    assert create_service(bad, None, None) is None
    good = create_service(tmp_path / "ok" / "mentor.db", None, None)
    assert good is not None
    good.store.close()

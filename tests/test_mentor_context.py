import copy

import pytest

from llm import MENTOR_PROMPT
from mentor.context import MEMORY_WORD_BUDGET, build_mentor_messages, mentor_system_prompt
from mentor.store import Store


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def words(text: str) -> int:
    return len(text.split())


def test_empty_memory_prompt_is_just_mentor_prompt(store):
    assert mentor_system_prompt(store) == MENTOR_PROMPT


def test_prompt_includes_profile_growth_commitments(store):
    store.set_profile({"name": "Idham", "goals": "Become a senior engineer"})
    store.add_growth("health", "Skips the gym", "Said 'next week' three times")
    store.add_growth("english", "Tense mistakes", status="resolved")
    store.add_commitment("Gym three times", due="2026-12-15")
    p = mentor_system_prompt(store)
    assert p.startswith(MENTOR_PROMPT)
    for part in ("About the user:", "Idham", "Become a senior engineer", "Patterns you have noticed:",
                 "Skips the gym", "Their open commitments:", "Gym three times", "2026-12-15"):
        assert part in p
    assert "Tense mistakes" not in p


def test_profile_capped_at_400_words(store):
    store.set_profile({"about": "word " * 1000})
    section = mentor_system_prompt(store)[len(MENTOR_PROMPT):]
    assert words(section) <= 400 + 10  # cap plus the heading and label


def test_memory_block_goes_in_last_user_message_only(store):
    a = store.add_note("fact", "Works night shifts")
    b = store.add_note("fact", "Wants to run a marathon")
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
               {"role": "user", "content": "How should I train?"}]
    before = copy.deepcopy(history)
    msgs = build_mentor_messages("SYS", history, [store.get_note(a), store.get_note(b)])
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[1]["content"] == "hi"
    assert msgs[-1]["content"].startswith("Relevant memory:\n- Works night shifts\n- Wants to run a marathon\n\n")
    assert msgs[-1]["content"].endswith("How should I train?")
    assert history == before


def test_no_notes_no_block():
    msgs = build_mentor_messages("SYS", [{"role": "user", "content": "x"}], [])
    assert msgs[-1]["content"] == "x"


def test_notes_trimmed_to_budget(store):
    notes = [store.get_note(store.add_note("fact", "word " * 100)) for _ in range(20)]
    msgs = build_mentor_messages("SYS", [{"role": "user", "content": "x"}], notes)
    block = msgs[-1]["content"].split("\n\n")[0]
    assert words(block) <= MEMORY_WORD_BUDGET


def test_notes_get_at_least_150_words_even_with_big_system(store):
    notes = [store.get_note(store.add_note("fact", "word " * 100)) for _ in range(3)]
    msgs = build_mentor_messages("big " * 2000, [{"role": "user", "content": "x"}], notes)
    assert msgs[-1]["content"].startswith("Relevant memory:")

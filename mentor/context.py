"""What the mentor reads before each reply: a fixed-size slice of memory, laid out for Ollama's cache.

The system message (prompt + profile + patterns + commitments) stays the same for a whole session, so
Ollama can reuse its work between turns. Notes retrieved for this message go in front of the last user
message instead, so changing them never invalidates the cached start of the conversation.
"""
from llm import HISTORY_LIMIT, MENTOR_PROMPT, _clean_history
from mentor.store import Note, Store

MEMORY_WORD_BUDGET = 1000
PROFILE_WORD_CAP = 400
MIN_NOTE_WORDS = 150
PROFILE_LABELS = {"name": "Name", "about": "Background", "goals": "Goals", "focus": "Current focus",
                  "style": "How to talk to them"}


def _words(text: str) -> int:
    return len(text.split())


def _cut(text: str, max_words: int) -> str:
    parts = text.split()
    return text if len(parts) <= max_words else " ".join(parts[:max_words]) + "…"


def mentor_system_prompt(store: Store) -> str:
    sections: list[str] = []

    lines, left = [], PROFILE_WORD_CAP
    for key, value in store.get_profile().items():
        if value and left > 0:
            value = _cut(value, left)
            left -= _words(value)
            lines.append(f"{PROFILE_LABELS[key]}: {value}")
    if lines:
        sections.append("About the user:\n" + "\n".join(lines))

    growth = store.active_growth(5)
    if growth:
        sections.append("Patterns you have noticed:\n" + "\n".join(
            f"- [{g['area']}] {g['title']} ({g['status']}, seen {g['evidence_count']} times)"
            + (f": {g['detail']}" if g["detail"] else "") for g in growth))

    commitments = store.list_commitments("open")[:5]
    if commitments:
        sections.append("Their open commitments:\n" + "\n".join(
            f"- {c['text']}" + (f" (due {c['due']})" if c["due"] else "") for c in commitments))

    return MENTOR_PROMPT + "".join("\n\n" + s for s in sections)


def build_mentor_messages(system: str, history: list[dict], notes: list[Note]) -> list[dict]:
    msgs = [{"role": "system", "content": system}, *_clean_history(history, HISTORY_LIMIT)]
    if not notes or msgs[-1]["role"] != "user":
        return msgs
    memory_part = system[len(MENTOR_PROMPT):] if system.startswith(MENTOR_PROMPT) else system
    budget = max(MIN_NOTE_WORDS, MEMORY_WORD_BUDGET - _words(memory_part)) - 2  # 2 = "Relevant memory:"
    lines = []
    for note in notes:
        text = note.text if _words(note.text) <= budget else (_cut(note.text, budget) if not lines else "")
        if not text:
            break
        lines.append(f"- {text}")
        budget -= _words(text) + 1
        if budget <= 0:
            break
    block = "Relevant memory:\n" + "\n".join(lines) + "\n\n"
    msgs[-1] = {"role": "user", "content": block + msgs[-1]["content"]}
    return msgs

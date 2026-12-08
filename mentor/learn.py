"""How the mentor learns: after a session, one structured Qwen call turns the transcript into memory.

Everything the model returns is validated before it touches the database, because a small model will
sometimes invent ids, statuses or empty entries.
"""
import logging
import re
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from llm import HIDDEN_TURNS, LLMError, OllamaUnavailable
from mentor.search import VectorIndex, fts_query
from mentor.store import GROWTH_STATUS, Store, now

log = logging.getLogger("companion.mentor")


class Interrupted(LLMError):
    """Background learning stepped aside for a live reply. Not the model's fault, so retry for free."""


RETRY_FREE = (OllamaUnavailable, Interrupted)  # failures that don't use up one of a session's attempts
# The model sometimes copies the status into the title: "Puts off the gym (noticed)".
_STATUS_SUFFIX = re.compile(r"\s*\((?:noticed|improving|resolved)\)\s*$", re.IGNORECASE)

CompleteJson = Callable[[list[dict], dict], Awaitable[dict]]
Embed = Callable[[list[str], str], Awaitable["object"]]

MAX_FACTS = 5
MAX_TEXT = 300
MAX_SUMMARY = 600
DUPLICATE_SIMILARITY = 0.9
CONSOLIDATE_EVERY = timedelta(days=7)
ROLL_UP_AFTER = timedelta(days=30)

_STR = {"type": "string"}
EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": _STR,
        "facts": {"type": "array", "items": {"type": "object", "properties": {
            "text": _STR, "importance": {"type": "integer"}}, "required": ["text", "importance"]}},
        "growth": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": ["integer", "null"]}, "area": _STR, "title": _STR, "detail": _STR,
            "status": {"type": "string", "enum": list(GROWTH_STATUS)}},
            "required": ["id", "area", "title", "detail", "status"]}},
        "commitments_new": {"type": "array", "items": {"type": "object", "properties": {
            "text": _STR, "due": {"type": ["string", "null"]}}, "required": ["text", "due"]}},
        "commitments_closed": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "integer"}, "status": {"type": "string", "enum": ["done", "dropped"]}},
            "required": ["id", "status"]}},
    },
    "required": ["summary", "facts", "growth", "commitments_new", "commitments_closed"],
}
SUMMARY_SCHEMA = {"type": "object", "properties": {"summary": _STR}, "required": ["summary"]}

EXTRACTION_PROMPT = (
    "You maintain the long-term memory of a personal mentor. Read the session transcript and return JSON.\n"
    "- summary: 2 or 3 sentences on what the user talked about and decided.\n"
    "- facts: at most 5 durable facts about the user worth remembering for months (background, goals, "
    "situation, preferences). Importance 1 (minor) to 5 (core to who they are). Skip small talk.\n"
    "- growth: weaknesses or patterns holding the user back, only with clear evidence in THIS session. "
    "If it is the same pattern as an existing item, reuse that item's id and update detail and status "
    "(noticed, improving, resolved). Use id null for a new pattern. Area is one word like career, health, "
    "study, money, habits, english, relationships.\n"
    "- commitments_new: concrete things the user said they will do, with a due date (YYYY-MM-DD) if one "
    "was given, else null.\n"
    "- commitments_closed: only existing open commitments the user clearly said they finished (done) or "
    "explicitly gave up (dropped). Missing a deadline or promising it again is not dropping it: leave it open, "
    "and do not add a repeated promise again as a new commitment.\n"
    "Only use the User lines as evidence about the user. When unsure, leave a list empty rather than guess."
)


@dataclass
class Extraction:
    summary: str = ""
    facts: list[tuple[str, int]] = field(default_factory=list)
    growth: list[dict] = field(default_factory=list)
    commitments_new: list[tuple[str, str | None]] = field(default_factory=list)
    commitments_closed: list[tuple[int, str]] = field(default_factory=list)


def extraction_messages(transcript: list[dict], growth: list[dict], commitments: list[dict]) -> list[dict]:
    lines = [f"{'User' if m['role'] == 'user' else 'Mentor'}: {m['content']}"
             for m in transcript if m["content"] not in HIDDEN_TURNS]
    existing = "\n".join(f"id {g['id']} | area: {g['area']} | status: {g['status']} | title: {g['title']}"
                         for g in growth) or "none"
    open_items = "\n".join(f"id {c['id']}: {c['text']}" for c in commitments) or "none"
    return [{"role": "system", "content": EXTRACTION_PROMPT},
            {"role": "user", "content": f"Existing growth items:\n{existing}\n\nOpen commitments:\n{open_items}"
                                        f"\n\nToday is {datetime.now():%Y-%m-%d}.\n\nTranscript:\n" + "\n".join(lines)}]


def _text(value, limit: int = MAX_TEXT) -> str:
    return value.strip()[:limit] if isinstance(value, str) else ""


def _items(raw: dict, key: str) -> list[dict]:
    value = raw.get(key)
    return [x for x in value if isinstance(x, dict)] if isinstance(value, list) else []


def validate_extraction(raw, growth_ids: set[int], commitment_ids: set[int]) -> Extraction:
    if not isinstance(raw, dict):
        return Extraction()
    ex = Extraction(summary=_text(raw.get("summary"), MAX_SUMMARY))
    for f in _items(raw, "facts"):
        text = _text(f.get("text"))
        if text and len(ex.facts) < MAX_FACTS:
            imp = f.get("importance")
            ex.facts.append((text, max(1, min(5, imp if isinstance(imp, int) else 3))))
    for g in _items(raw, "growth"):
        gid, title, status = g.get("id"), _STATUS_SUFFIX.sub("", _text(g.get("title"))), g.get("status")
        if not title or status not in GROWTH_STATUS or (gid is not None and gid not in growth_ids):
            continue
        ex.growth.append({"id": gid, "area": _text(g.get("area"), 40) or "general", "title": title,
                          "detail": _text(g.get("detail")), "status": status})
    for c in _items(raw, "commitments_new"):
        text, due = _text(c.get("text")), c.get("due")
        if text:
            ex.commitments_new.append((text, _text(due, 40) or None))
    closed = set()
    for c in _items(raw, "commitments_closed"):
        cid, status = c.get("id"), c.get("status")
        if cid in commitment_ids and status in ("done", "dropped") and cid not in closed:
            closed.add(cid)
            ex.commitments_closed.append((cid, status))
    return ex


def _normal(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip(" .")


def _find_duplicate(store: Store, index: VectorIndex, text: str, vec) -> int | None:
    if vec is not None:
        for id, score in index.search(vec, k=5):
            note = store.get_note(id)
            if score >= DUPLICATE_SIMILARITY and note and note.kind == "fact":
                return id
    match = fts_query(text)
    if match:
        for id in store.fts_search(match, limit=20):
            note = store.get_note(id)
            if note and note.kind == "fact" and _normal(note.text) == _normal(text):
                return id
    return None


async def apply_extraction(store: Store, index: VectorIndex, session_id: int, ex: Extraction, embed: Embed) -> None:
    """Write one session's lessons and mark it processed, all in one transaction: all or nothing."""
    texts = [t for t, _ in ex.facts] + ([ex.summary] if ex.summary else [])
    vecs = await embed(texts, "document") if texts else None  # the slow part, before taking the write lock
    new_vectors: list[tuple[int, object]] = []

    with store.transaction():
        for i, (text, importance) in enumerate(ex.facts):
            vec = vecs[i] if vecs is not None else None
            dup = _find_duplicate(store, index, text, vec)
            if dup is not None:
                store.update_note(dup, importance=max(store.get_note(dup).importance, importance))
                store.touch_notes([dup])
                continue
            note_id = store.add_note("fact", text, importance, session_id, embedding=vec)
            if vec is not None:
                new_vectors.append((note_id, vec))

        if ex.summary:
            vec = vecs[-1] if vecs is not None else None
            note_id = store.add_note("session", ex.summary, 2, session_id, embedding=vec)
            if vec is not None:
                new_vectors.append((note_id, vec))

        existing = {g["id"]: g for g in store.list_growth()}
        for g in ex.growth:
            if g["id"] is None:
                store.add_growth(g["area"], g["title"], g["detail"], g["status"])
            elif g["id"] in existing:  # the user may have deleted it in the Memory panel meanwhile
                old = existing[g["id"]]
                store.update_growth(g["id"], area=g["area"], title=g["title"], detail=g["detail"] or old["detail"],
                                    status=g["status"], evidence_count=old["evidence_count"] + 1, last_seen=now())

        for text, due in ex.commitments_new:
            store.add_commitment(text, due)
        for cid, status in ex.commitments_closed:
            store.update_commitment(cid, status=status)  # a deleted id simply updates nothing
        store.mark_processed(session_id)

    for note_id, vec in new_vectors:  # only once the database has them
        index.add(note_id, vec)


async def process_session(store: Store, index: VectorIndex, session_id: int,
                          complete_json: CompleteJson, embed: Embed) -> bool:
    growth = store.list_growth()
    commitments = store.list_commitments("open")
    messages = extraction_messages(store.session_messages(session_id), growth, commitments)
    try:
        raw = await complete_json(messages, EXTRACTION_SCHEMA)
    except RETRY_FREE as e:
        log.info("Mentor learning postponed for session %s: %s", session_id, e)
        return False
    except LLMError as e:
        store.record_attempt(session_id)  # only real model failures count towards the 3 tries
        log.warning("Mentor learning failed for session %s: %s", session_id, e)
        return False
    ex = validate_extraction(raw, {g["id"] for g in growth}, {c["id"] for c in commitments})
    await apply_extraction(store, index, session_id, ex, embed)
    return True


async def backfill_embeddings(store: Store, index: VectorIndex, embed: Embed, batch: int = 32) -> int:
    notes = store.notes_missing_embedding(batch)
    if not notes:
        return 0
    vecs = await embed([n.text for n in notes], "document")
    if vecs is None:
        return 0
    for note, vec in zip(notes, vecs):
        store.set_embedding(note.id, vec)
        index.add(note.id, vec)
    return len(notes)


async def consolidate(store: Store, index: VectorIndex, complete_json: CompleteJson, embed: Embed,
                      now_: datetime) -> int:
    last = store.get_meta("last_consolidated")
    if last and now_ - datetime.fromisoformat(last) < CONSOLIDATE_EVERY:
        return 0
    cutoff = (now_ - ROLL_UP_AFTER).isoformat(timespec="seconds")
    months: dict[str, list] = defaultdict(list)
    offset = 0
    while batch := store.list_notes("session", limit=500, offset=offset):
        for note in batch:
            if note.created_at < cutoff:
                months[note.created_at[:7]].append(note)
        offset += len(batch)

    rolled = 0
    for month, notes in sorted(months.items()):
        notes.sort(key=lambda n: n.created_at)
        joined = "\n".join(f"- {n.text}" for n in notes)
        try:
            raw = await complete_json([
                {"role": "system", "content": "Merge these mentoring session summaries from one month into one "
                                              "short paragraph (at most 5 sentences) about the user: what they "
                                              "worked on, decided and struggled with. Return JSON."},
                {"role": "user", "content": joined}], SUMMARY_SCHEMA)
        except LLMError as e:
            log.warning("Mentor consolidation failed for %s: %s", month, e)
            continue
        summary = _text(raw.get("summary") if isinstance(raw, dict) else None, MAX_SUMMARY)
        if not summary:
            continue
        text = f"{month}: {summary}"
        vecs = await embed([text], "document")
        note_id = store.add_note("period", text, 3, embedding=vecs[0] if vecs is not None else None)
        if vecs is not None:
            index.add(note_id, vecs[0])
        for n in notes:
            store.update_note(n.id, archived=True)
            index.remove(n.id)
        rolled += 1

    store.prune_messages(90)
    store.set_meta("last_consolidated", now_.isoformat(timespec="seconds"))
    return rolled

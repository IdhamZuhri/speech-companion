# Mentor Companion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a third companion, **Mentor**, with long-term memory: a profile, learned facts, a weakness (growth) tracker and commitments. It learns in the background after each session and retrieves a small, fixed-size slice of memory for each reply.

**Architecture:** A new `mentor/` package (store, search, context, learn, service, api) holds everything memory-related. Only the Mentor path in `server.py` and `app.js` touches it. SQLite with FTS5 handles storage and word search. Meaning search uses Ollama `nomic-embed-text` vectors kept in SQLite and compared with NumPy, and switches off cleanly if the model is missing. Learning is one structured-JSON Qwen call per finished session, run by a background worker only while no reply is being generated.

**Tech Stack:** Python 3.12, FastAPI, sqlite3 (stdlib, FTS5), NumPy (already installed), httpx, Ollama (`qwen3.5:4b`, `nomic-embed-text`), vanilla JS/CSS.

**Spec:** `docs/superpowers/specs/2026-12-08-mentor-companion-design.md`

## Global Constraints

- No new Python packages; no database server. The only new install is the Ollama model `nomic-embed-text` (~274 MB), pulled by `start.bat`.
- Database file: `data/mentor.db` (WAL mode). `data/` is gitignored.
- Practice and Think modes behave exactly as before. They store nothing, and all 31 existing tests pass unchanged.
- Memory in each prompt is about **1,000 words** at most. Profile fields total at most **400 words**. At most **5** retrieved notes, **5** growth items and **5** open commitments.
- The mentor speaks **3 to 6 short sentences** in spoken English with no markdown or lists, and up to about 10 sentences when asked for detail.
- Learning: only sessions with **≥ 2 user turns**. At most **5** new facts per session. Up to **3** attempts per session. A session ends after **10 minutes** idle.
- Duplicate facts: cosine **≥ 0.9**, or the same normalised text when there are no embeddings.
- Consolidation: at most **weekly**. Session summaries older than **30 days** become one `period` note per month. Resolved growth items older than **90 days** leave the prompt. Raw messages of processed sessions older than **90 days** are deleted.
- Embeddings use the `search_query: ` / `search_document: ` prefixes and are stored as float32, L2-normalised.

## Review Focus

1. **User text with FTS syntax characters** (`"`, `*`, `-`, `:`, `NEAR`, `AND`, `(`) must never raise. Search returns normal results. → test in Task 2.
2. **Ollama down or embed model missing** during a reply or background job: the reply still works with word search only, and the session stays unprocessed for a retry. → tests in Tasks 2 and 5.
3. **Qwen returns malformed JSON, unknown ids or bad statuses**: invalid parts are dropped and the rest is applied. → test in Task 5.
4. **Two browser tabs in Mentor mode at once**: each connection gets its own session. Ending one doesn't end the other. → test in Task 6.
5. **First run with an empty memory**: the system prompt is valid, there is no "Relevant memory" block, and the Memory panel shows empty states. → tests in Tasks 4 and 7.

---

## File Structure

| File | Responsibility |
|---|---|
| `mentor/__init__.py` | empty package marker |
| `mentor/store.py` | SQLite schema, migrations, and data access for every mentor table |
| `mentor/search.py` | FTS query building, in-memory vector index, hybrid ranking |
| `mentor/context.py` | Builds the mentor system prompt and the message list for each reply |
| `mentor/learn.py` | Extraction schema, validation, applying results, consolidation |
| `mentor/service.py` | `MentorService`: sessions per connection, reply hooks, background worker |
| `mentor/api.py` | REST router `/api/mentor/...` for the Memory panel |
| `llm.py` (modify) | `MENTOR_PROMPT`, mentor recap prompt, `CHECK_IN`, `complete_json()`, `embed()` |
| `server.py` (modify) | Mentor branch in the WebSocket; mounts the router; starts and stops the service |
| `static/*` (modify) | Mentor mode button, empty state with check-in, Memory panel |
| `start.bat`, `.gitignore`, `README.md` (modify) | Pull the embed model, ignore `data/`, document the mentor |
| `scripts/mentor_smoke.py` | End-to-end check against a running server (not part of pytest) |

---

### Task 1: Memory store

**Files:**
- Create: `mentor/__init__.py`, `mentor/store.py`
- Test: `tests/test_mentor_store.py`

**Interfaces:**
- Produces:
  - `PROFILE_KEYS = ("name", "about", "goals", "focus", "style")`, `GROWTH_STATUS = ("noticed", "improving", "resolved")`, `COMMIT_STATUS = ("open", "done", "dropped")`, `NOTE_KINDS = ("fact", "session", "period")`
  - `@dataclass Note(id:int, kind:str, text:str, importance:int, created_at:str, last_used_at:str|None, use_count:int, session_id:int|None, archived:bool)`
  - `class Store(path: str | Path)`, where `":memory:"` is allowed. The constructor creates parent directories, runs migrations, and sets WAL for files. `close()`.
  - meta: `get_meta(key) -> str|None`, `set_meta(key, value)`
  - profile: `get_profile() -> dict[str,str]` (all keys, `""` default), `set_profile(values: dict) -> None` (unknown keys ignored)
  - notes: `add_note(kind, text, importance=3, session_id=None, embedding: np.ndarray|None=None) -> int`, `get_note(id) -> Note|None`, `list_notes(kind=None, include_archived=False, limit=100, offset=0) -> list[Note]` (newest first), `update_note(id, **fields) -> bool` (fields: text, importance, archived), `delete_note(id) -> bool`, `touch_notes(ids: list[int])`, `fts_search(match: str, limit=20) -> list[int]` (bm25 order, non-archived), `set_embedding(id, vec)`, `all_embeddings() -> tuple[list[int], np.ndarray]` (non-archived only, shape `(n, d)`, or `(0, 0)`), `notes_missing_embedding(limit=50) -> list[Note]`
  - growth: `add_growth(area, title, detail="", status="noticed") -> int`, `update_growth(id, **fields) -> bool` (area, title, detail, status, evidence_count, last_seen), `delete_growth(id) -> bool`, `list_growth() -> list[dict]`, `active_growth(limit=5) -> list[dict]` (status ≠ resolved, ordered by evidence_count desc then last_seen desc)
  - commitments: `add_commitment(text, due=None) -> int`, `update_commitment(id, **fields) -> bool` (text, due, status; setting done or dropped stamps closed_at), `delete_commitment(id) -> bool`, `list_commitments(status=None) -> list[dict]`
  - sessions: `start_session() -> int`, `add_message(session_id, role, content)`, `end_session(id)`, `session_messages(id) -> list[dict]` (`{role, content}`), `pending_sessions(min_user_turns=2, max_attempts=3) -> list[int]` (ended, unprocessed), `mark_processed(id)`, `record_attempt(id) -> int`, `prune_messages(older_than_days=90) -> int`
  - Invalid status values raise `ValueError`. Timestamps are local ISO strings (`datetime.now().isoformat(timespec="seconds")`).

- [ ] **Step 1: Write failing tests** in `tests/test_mentor_store.py` using `Store(":memory:")`:
  - `test_new_store_has_schema_version_and_empty_profile`: `get_meta("schema_version") == "1"`; `get_profile() == {k: "" for k in PROFILE_KEYS}`.
  - `test_profile_round_trip_ignores_unknown_keys`: `set_profile({"name": "Idham", "hack": "x"})` → `get_profile()["name"] == "Idham"`, and `"hack"` is not in the result.
  - `test_reopening_file_keeps_data(tmp_path)`: add a note, close, reopen the same path, the note is still there and migrations are not re-run (the version is still `"1"`).
  - `test_fts_finds_note_and_respects_delete_and_archive`: add "I delay going to the gym", `fts_search('"gym"') == [id]`; after `update_note(id, archived=True)` → `[]`; a deleted note is gone from FTS.
  - `test_embeddings_round_trip`: `add_note(..., embedding=np.array([3,4],float32))` → `all_embeddings()` returns ids `[id]` and a row equal to `[0.6, 0.8]` (normalised).
  - `test_growth_status_validated_and_active_order`: `add_growth(..., status="bad")` raises `ValueError`; `active_growth()` excludes resolved and orders by evidence_count.
  - `test_commitment_close_stamps_closed_at`: `update_commitment(id, status="done")` sets `closed_at`; `list_commitments("open")` excludes it.
  - `test_pending_sessions_needs_two_user_turns_and_end`: a session with 1 user message or not ended is not pending; one with 2 user messages that has ended is; after `mark_processed` it is not; after 3 `record_attempt` calls it is not.

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_mentor_store.py -q`. Expected: FAIL (module not found).

- [ ] **Step 3: Implement `mentor/store.py`.** Migrations are a list `MIGRATIONS: list[Callable[[sqlite3.Connection], None]]`. Version N means the first N have run. Migration 1 creates every table from the spec section 2, plus `sessions.attempts INTEGER DEFAULT 0`. `notes_fts` is `fts5(text, content='notes', content_rowid='id')` with insert, delete and update triggers. Use `check_same_thread=False` and one `threading.Lock` around writes. Store embeddings as `vec.astype(np.float32).tobytes()` after L2 normalisation.

- [ ] **Step 4: Run** the same command. Expected: all pass.

- [ ] **Step 5: Commit** `git add mentor tests/test_mentor_store.py && git commit -m "Add mentor memory store (SQLite + FTS5)"`

---

### Task 2: Search and ranking

**Files:**
- Create: `mentor/search.py`
- Test: `tests/test_mentor_search.py`

**Interfaces:**
- Consumes: `Store`, `Note` (Task 1).
- Produces:
  - `fts_query(text: str) -> str | None`: lowercase word tokens `[a-z0-9']+`, drop stop words (a small built-in English list) and words shorter than 3 letters, dedupe, keep up to 12, and wrap each in double quotes, joined with ` OR `. Returns `None` if nothing is left.
  - `class VectorIndex`: `load(store)`, `add(id, vec)`, `remove(id)`, `search(vec, k=20) -> list[tuple[int, float]]` (cosine, descending), `most_similar(vec) -> tuple[int, float] | None`, `__len__`.
  - `fuse(rankings: list[list[int]], k: int = 60) -> dict[int, float]` (reciprocal rank fusion).
  - `rank_notes(store, index, text, query_vec: np.ndarray | None, limit=5) -> list[Note]`. Fused score × `(1 + 0.1*(importance-3))` × `1.1` if created within 30 days. Calls `store.touch_notes` on the result.

- [ ] **Step 1: Write failing tests:**
  - `test_fts_query_quotes_words_and_drops_stopwords`: `fts_query("How do I stop delaying the gym?") == '"stop" OR "delaying" OR "gym"'`.
  - `test_fts_query_neutralises_syntax`, parametrised over `['"', '*', 'NEAR(a b)', 'gym -work', 'a:b', 'AND OR NOT', '((']`: `store.fts_search(q)` doesn't raise for any non-None result (a real `Store(":memory:")` with one note).
  - `test_fts_query_none_for_empty`: `fts_query("?? a an") is None`.
  - `test_vector_index_search_and_remove`: three unit vectors; `search` order is correct; after `remove`, the id is absent.
  - `test_fuse_rewards_agreement`: an id ranked 2nd in both lists beats an id ranked 1st in only one.
  - `test_rank_notes_word_only_when_no_vector`: with `query_vec=None` and an empty index, it returns the matching notes and touches them (`use_count == 1`).
  - `test_rank_notes_importance_breaks_ties`: two equally matching notes; the importance-5 one comes first.

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_mentor_search.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `mentor/search.py`** to the interfaces above. The index holds `ids: list[int]` and a normalised `float32` matrix; `add` and `remove` rebuild with `np.vstack` / masking.
- [ ] **Step 4: Run** it again. Expected: pass.
- [ ] **Step 5: Commit** `git commit -m "Add mentor hybrid search"` (stage `mentor/search.py` and the test).

---

### Task 3: Ollama helpers and mentor prompts in `llm.py`

**Files:**
- Modify: `llm.py`
- Test: `tests/test_llm.py` (append)

**Interfaces:**
- Produces:
  - `EMBED_MODEL = "nomic-embed-text"`
  - `async def embed(texts: list[str], kind: Literal["query", "document"], client=None) -> np.ndarray | None`: POST `http://localhost:11434/api/embed` with `{"model": EMBED_MODEL, "input": [prefix + t ...], "keep_alive": KEEP_ALIVE}`. Returns a float32 array of shape `(len(texts), d)`. Returns `None` on any HTTP error, connect error or timeout (3 s connect, 30 s total). Never raises.
  - `async def complete_json(messages: list[dict], schema: dict, client=None) -> dict`: POST `/api/chat` with `stream: False, think: False, format: schema, keep_alive`, and `options: {"temperature": 0.2}`. Returns the parsed `message.content`. Raises `LLMError` on connection, HTTP or JSON failure.
  - `CHECK_IN = "(Check-in: greet me briefly and follow up on my open commitments, or ask what I'm working on.)"`
  - `MENTOR_PROMPT: str`, which must contain these phrases verbatim: `"mature, honest mentor"`, `"give two or three options and say which you would pick"`, `"name it kindly, with the evidence"`, `"Never flatter"`, `"one clear next step or one sharp question"`, plus `_spoken_rules("3 to 6")` and "If they ask for detail, you may use up to 10 sentences."
  - `RECAP_PROMPTS["mentor"]` with the labelled lines `'Key advice: ...'`, `'Your commitments: ...'`, `'Watch out for: ...'`, `'Next step: ...'`.
  - `build_recap_messages` also skips `CHECK_IN` lines.

- [ ] **Step 1: Write failing tests** (with `httpx.MockTransport`, like the existing `stream_reply` tests):
  - `test_embed_prefixes_and_shapes`: the mock checks the request `input == ["search_query: hi"]` and returns `{"embeddings": [[1.0, 0.0]]}` → shape `(1, 2)`.
  - `test_embed_returns_none_when_model_missing`: the mock returns 404 → `None`.
  - `test_complete_json_sends_schema_and_parses`: the mock asserts `body["format"] == schema` and `body["stream"] is False`, and returns `{"message": {"content": "{\"a\": 1}"}}` → `{"a": 1}`.
  - `test_complete_json_bad_json_raises_llmerror`.
  - `test_mentor_prompt_rules`: the required phrases are in `MENTOR_PROMPT`.
  - `test_recap_skips_check_in`.

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_llm.py -q`. Expected: the new tests fail and the old ones pass.
- [ ] **Step 3: Implement** in `llm.py`.
- [ ] **Step 4: Run** the full suite `.venv\Scripts\python -m pytest -q`. Expected: all pass, including the original 31.
- [ ] **Step 5: Commit** `git commit -m "Add mentor prompt, JSON completion and embeddings to llm"`

---

### Task 4: Mentor context building

**Files:**
- Create: `mentor/context.py`
- Test: `tests/test_mentor_context.py`

**Interfaces:**
- Consumes: `Store` (Task 1), `Note`, `MENTOR_PROMPT` (Task 3), `_clean_history` and `HISTORY_LIMIT` from `llm.py`.
- Produces:
  - `MEMORY_WORD_BUDGET = 1000`, `PROFILE_WORD_CAP = 400`
  - `mentor_system_prompt(store) -> str`: `MENTOR_PROMPT`, then "About the user:" with the non-empty profile fields (labels Name, Background, Goals, Current focus, How to talk to them), capped at 400 words in total, then "Patterns you have noticed:" with `active_growth(5)` lines like `- [area] title (status, seen N times): detail`, then "Their open commitments:" with up to 5 open items including due dates. Sections with no data are left out entirely.
  - `build_mentor_messages(system: str, history: list[dict], notes: list[Note]) -> list[dict]`: system message, then the cleaned history. If `notes` is not empty, the **last user message** gets the prefix `"Relevant memory:\n- note1\n- note2\n\n"`, with notes trimmed in order to fit `MEMORY_WORD_BUDGET - words(system memory part)` and at least 150 words. The original `history` list is never mutated.

- [ ] **Step 1: Write failing tests:**
  - `test_empty_memory_prompt_is_just_mentor_prompt`: a new store → `mentor_system_prompt(store) == MENTOR_PROMPT`.
  - `test_prompt_includes_profile_growth_commitments`: with data present, it contains "About the user:", the name, "Patterns you have noticed:", "Their open commitments:"; a resolved growth item is absent.
  - `test_profile_capped_at_400_words`: a 1,000-word `about` → the profile section has ≤ 400 words.
  - `test_memory_block_goes_in_last_user_message_only`: history user/assistant/user plus two notes → `msgs[-1]["content"].startswith("Relevant memory:")`, the earlier user message is unchanged, and the input history is unchanged.
  - `test_no_notes_no_block`.
  - `test_notes_trimmed_to_budget`: 20 notes of 100 words each → the block has ≤ 1,000 words.

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_mentor_context.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: pass.
- [ ] **Step 5: Commit** `git commit -m "Add mentor context building"`

---

### Task 5: Learning and consolidation

**Files:**
- Create: `mentor/learn.py`
- Test: `tests/test_mentor_learn.py`

**Interfaces:**
- Consumes: `Store`, `VectorIndex`, `complete_json` and `embed` signatures (Task 3), `CHECK_IN`.
- Produces:
  - `EXTRACTION_SCHEMA: dict`: a JSON schema with required keys `summary` (string), `facts` (array of `{text: string, importance: integer}`), `growth` (array of `{id: integer|null, area, title, detail: string, status: enum GROWTH_STATUS}`), `commitments_new` (array of `{text: string, due: string|null}`), `commitments_closed` (array of `{id: integer, status: enum ["done","dropped"]}`).
  - `@dataclass Extraction(summary: str, facts: list[tuple[str,int]], growth: list[dict], commitments_new: list[tuple[str,str|None]], commitments_closed: list[tuple[int,str]])`
  - `extraction_messages(transcript: list[dict], growth: list[dict], commitments: list[dict]) -> list[dict]`. The system prompt tells Qwen to record only durable facts about the user, only weaknesses with evidence in this session, to reuse an existing growth id when it is the same pattern, and to be empty rather than guess. The transcript skips `CHECK_IN` and labels lines `User:` / `Mentor:`.
  - `validate_extraction(raw: dict, growth_ids: set[int], commitment_ids: set[int]) -> Extraction`: drops non-dict items, empty text, unknown ids and bad statuses; clamps importance to 1–5; keeps at most 5 facts; truncates text fields to 300 characters and the summary to 600. Never raises on bad shapes; returns an empty `Extraction` instead.
  - `async def apply_extraction(store, index, session_id, ex, embed) -> None`:
    - Embeds the summary and facts in one `embed(..., "document")` call; if that returns `None`, it saves them without vectors.
    - Facts go through deduplication: cosine ≥ 0.9 via `index.most_similar`, or the same normalised text (lowercase, collapsed spaces) among existing facts. A duplicate gets `importance = max(old, new)` and is touched instead of inserted.
    - The summary becomes a `session` note with importance 2.
    - Growth with an id → update the fields, `evidence_count + 1`, `last_seen` = now. Without an id → `add_growth`.
    - Commitments are added and closed as listed.
  - `async def process_session(store, index, session_id, complete_json, embed) -> bool`: calls `record_attempt`, builds messages from the session plus `list_growth()` and the open commitments, then `complete_json(..., EXTRACTION_SCHEMA)`, then validate, apply and `mark_processed`. On `LLMError` it returns `False` without marking.
  - `async def consolidate(store, index, complete_json, embed, now: datetime) -> int`. Runs only when `meta last_consolidated` is missing or ≥ 7 days old. It groups non-archived `session` notes older than 30 days by `YYYY-MM`. For each month it makes one `complete_json` call with schema `{summary: string}`, adds a `period` note (importance 3) and archives the originals (also removing them from the index). It then calls `prune_messages(90)`, sets `last_consolidated`, and returns the number of months rolled up.
  - `async def backfill_embeddings(store, index, embed, batch=32) -> int`.

- [ ] **Step 1: Write failing tests** with fake async `complete_json` and `embed` functions:
  - `test_validate_drops_bad_items`: raw with an unknown growth id, `status: "great"`, an empty fact, 8 facts, importance 9, and a string where a list is expected → the result has ≤ 5 facts, importance 5, and no invalid growth or commitment entries.
  - `test_validate_garbage_returns_empty`: `validate_extraction("nope", set(), set())` gives an empty Extraction.
  - `test_process_session_writes_memory`: the fake returns a summary, 2 facts, 1 new growth item, 1 new commitment → the store has 1 session note, 2 facts, 1 growth item, 1 open commitment, and the session is processed.
  - `test_existing_growth_updated_not_duplicated`: an existing growth id in the output → `evidence_count == 2` and still one row.
  - `test_duplicate_fact_bumps_existing` (with an embed fake returning identical vectors) and `test_duplicate_fact_text_match_without_embeddings` (embed returns None).
  - `test_llm_failure_leaves_session_pending`: the fake raises `LLMError` → returns False, still in `pending_sessions()`, and attempts == 1.
  - `test_check_in_not_in_transcript`.
  - `test_consolidate_rolls_up_old_months`: 3 session notes from 40 days ago in the same month → 1 `period` note, originals archived, returns 1; a second call the same day returns 0.

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_mentor_learn.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: pass.
- [ ] **Step 5: Commit** `git commit -m "Add mentor learning and consolidation"`

---

### Task 6: Mentor service, REST API and server wiring

**Files:**
- Create: `mentor/service.py`, `mentor/api.py`
- Modify: `server.py` (lifespan, router, mentor branch in `ws_endpoint`, `Connection.run_turn` reply hook), `.gitignore` (add `data/`)
- Test: `tests/test_mentor_service.py`, `tests/test_mentor_api.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces:
  - `class MentorService(store, index, complete_json, embed, idle_seconds=600)`:
    - `async def prepare_turn(conn_id: str, history: list[dict]) -> list[dict]`. Starts a session for `conn_id` if none is open, and caches `mentor_system_prompt` for that session. Records the last history message if it's from the user (including `CHECK_IN`). Embeds the query (`"query"`) and calls `rank_notes(..., limit=5)`, then returns `build_mentor_messages`. Skips retrieval for `CHECK_IN`.
    - `def record_reply(conn_id: str, text: str)`: saves the assistant message to the open session.
    - `def end(conn_id: str)`: ends that session (if any) and wakes the worker.
    - `def reply_started()` / `def reply_finished()`: a busy counter.
    - `async def start()` / `async def stop()`. The worker loop wakes on `end()` or every 60 s. While the busy counter is above 0 it waits. Then it: ends sessions idle longer than `idle_seconds`, processes `pending_sessions()` one at a time, runs `backfill_embeddings`, and runs `consolidate`. It catches and logs every exception and never crashes.
  - `mentor/api.py`: `router = APIRouter(prefix="/api/mentor")` with a dependency `get_service` that is overridden by the server. Routes:
    - `GET` / `PUT /profile`
    - `GET /growth`, `PATCH` / `DELETE /growth/{id}`
    - `GET /commitments?status=`, `POST /commitments` `{text, due}`, `PATCH` / `DELETE /commitments/{id}`
    - `GET /notes?q=&limit=50`. With `q` it uses `rank_notes` (word-only), otherwise `list_notes`. Results are `{id, kind, text, importance, created_at}`.
    - `DELETE /notes/{id}`, which also removes the note from the index.
    - Unknown ids return 404. A `ValueError` (bad status) returns 422.
  - `server.py`:
    - The lifespan creates `Store(os.environ.get("MENTOR_DB") or ROOT / "data" / "mentor.db")`, a `VectorIndex` loaded from it, and a `MentorService`, then calls `start()`. On shutdown it calls `stop()` and `close()`.
    - `app.include_router(router)`.
    - In `ws_endpoint`, each `Connection` gets `conn_id = uuid4().hex`. For `type == "chat"` with `mode == "mentor"`, messages come from `await service.prepare_turn(conn_id, history)`, and `run_turn` gets an `on_reply` callback that calls `record_reply` with the full reply text when it finishes. Partial text is recorded when a reply is cancelled.
    - `reply_started()` / `reply_finished()` wrap every `run_turn` (all modes, so learning never competes with a live reply).
    - A new `{"type": "end_session"}` message, and `WebSocketDisconnect`, both call `service.end(conn_id)`.
    - Recap with `mode == "mentor"` uses `build_recap_messages("mentor", history)`.
    - The practice and think branches are otherwise untouched.

- [ ] **Step 1: Write failing tests:**
  - `test_two_connections_get_separate_sessions`: `prepare_turn("a", ...)`, `prepare_turn("b", ...)`, `end("a")` → session a is ended and b is still open.
  - `test_prepare_turn_records_user_and_reply`: after `prepare_turn` and `record_reply`, `session_messages` contains both.
  - `test_prepare_turn_works_when_embed_returns_none`: returns messages (word search only).
  - `test_system_prompt_stable_within_session`: add a growth item between two turns → both turns' system messages are identical. After `end` and a new session, the new item appears.
  - `test_worker_waits_while_busy`: `reply_started()`, then end a 2-turn session and let the loop run once → not processed; after `reply_finished()` and a run → processed.
  - API tests (`fastapi.testclient.TestClient` on a bare `FastAPI()` with the router and `get_service` overridden to a service on `Store(":memory:")`):
    - `test_profile_put_get`;
    - `test_growth_patch_bad_status_422`;
    - `test_commitments_crud`;
    - `test_notes_search_and_delete`;
    - `test_unknown_id_404`.
- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_mentor_service.py tests/test_mentor_api.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the service and API, then wire up `server.py` and add `data/` to `.gitignore`.
- [ ] **Step 4: Run** the full suite. Expected: all pass. Then start the server on port 8766 and check that `curl http://127.0.0.1:8766/api/mentor/profile` returns the five empty keys.
- [ ] **Step 5: Commit** `git commit -m "Add mentor service, memory API and server wiring"`

---

### Task 7: Mentor UI

**Files:**
- Modify: `static/index.html`, `static/app.js`, `static/style.css`

**Interfaces:**
- Consumes: the WebSocket message types (`chat` / `recap` with `mode: "mentor"`, and `end_session`), the REST routes (Task 6), and `options.check_in` (add `"check_in": CHECK_IN` to `/api/options` in `server.py`).
- Produces (UI behaviour):
  - **Mode switch:** a third button `data-mode="mentor"` labelled **Mentor**. The sliding thumb works for three positions. The 520 px layout keeps the switch usable; it may shorten labels to "Practice / Think / Mentor".
  - **`COPY.mentor`:** title `Your <em>mentor</em>.`, blurb "Bring a goal, a problem or an idea. I remember what matters and keep you improving.", and chips "Help me plan my week", "I'm stuck on something", "Review my progress".
  - **Mentor empty state:** a **Check in** button (sends `CHECK_IN` as a hidden user turn, the same pattern as `startScenario`). Up to 3 open commitments are listed from `GET /api/mentor/commitments?status=open`, or the line "No open commitments yet." if there are none.
  - **Ending a session:** sends `{type:"end_session"}` when pressing New in mentor mode, switching away from mentor, and on `beforeunload`.
  - **Memory button:** an icon button `#memory-btn` in the top bar, visible only when `body[data-mode="mentor"]`. It opens `#memory`, a right side panel in the existing `.panel` style at full height under the top bar, with four tabs:
    - **Profile:** 5 textareas with labels Name, Background, Goals, Current focus, How to talk to me, a live word counter "N / 400 words" (turns red over 400), and a Save button.
    - **Growth:** grouped by status. Each item has its title, area, "seen N×", a status select and a delete button.
    - **Commitments:** an add field and a list with Done / Drop / Delete buttons.
    - **Notes:** a search input (debounced 250 ms) and a list showing kind, date and text, with a delete button.

    Each tab has an empty-state line. Escape or clicking outside closes the panel, and it uses the same open/close pattern as the settings panel.
  - **Recap labels:** add `Key advice|Your commitments|Watch out for` to `RECAP_LABELS` (`Next step` already exists).
  - Practice and think rendering stays unchanged.

- [ ] **Step 1: Implement the HTML and CSS.** Add an `i-brain` (memory) icon to the sprite.
- [ ] **Step 2: Implement the JS** as described above.
- [ ] **Step 3: Verify.** Run `node --check static/app.js`. Start the test server on port 8766. Take headless Chrome screenshots (temporary `static/_preview.html` harness, deleted afterwards) of: the mentor empty state, the Memory panel Profile tab (empty), and the Growth tab with two seeded items. Check them visually at 1440×900 and 390 px wide.
- [ ] **Step 4: Verify** the practice and think empty states look identical to before (screenshots).
- [ ] **Step 5: Commit** `git commit -m "Add Mentor mode and Memory panel UI"`

---

### Task 8: Setup, docs and end-to-end check

**Files:**
- Modify: `start.bat`, `README.md`
- Create: `scripts/mentor_smoke.py`

- [ ] **Step 1: In `start.bat`,** after Ollama is answering, add: `ollama list | findstr /b "nomic-embed-text" >nul || (echo [setup] Downloading memory search model ^(~274 MB, one time^)... & ollama pull nomic-embed-text)`. A failure must not stop startup.
- [ ] **Step 2: README.** Add a "Mentor" section covering: what it does, the Memory panel, where the data lives (`data/mentor.db`, back it up by copying), that it learns after a session ends (New, switching mode, closing the tab, or 10 min idle), and that memory is only for Mentor. Add `mentor/` to the Parts table.
- [ ] **Step 3: Write `scripts/mentor_smoke.py`** (takes the port as an argument, default 8766). It uses `websockets` (already installed, version 17). It sends 2 mentor chat turns ("I want to get fit but I keep skipping the gym.", "I'll go three times next week, promise."), waits for `done`, sends `end_session`, and polls `/api/mentor/growth` and `/api/mentor/commitments?status=open` for up to 60 s. It prints what it found and exits with code 0 if at least one growth item or commitment was written.
- [ ] **Step 4: Run** the full suite, then the smoke script against the test server on port 8766. Expected: all tests pass, and the smoke script prints the learned items and exits 0. Run the test server with `MENTOR_DB` pointing into the scratchpad, so tests never touch your real memory file. Stop the test server afterwards.
- [ ] **Step 5: Commit** `git commit -m "Document Mentor, pull memory model on start, add smoke test"`

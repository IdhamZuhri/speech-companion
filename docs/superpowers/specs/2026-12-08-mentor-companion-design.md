# Mentor Companion — Design

Date: 2026-12-08
Status: approved in conversation ("if you already have the same page with me, write the plan")

## Intent

A third companion in Speech Companion: a **mature mentor and assistant**, "my own Jarvis". It gives real,
valuable ideas, suggestions and solutions to whatever the user brings (career, studies, business, health,
English, habits — anything). It **notices the user's weaknesses over time and keeps pushing them to improve**.
It becomes personal and close because it **remembers**: who the user is, their goals, the patterns it has
seen, and what they committed to.

The other two companions (Speaking practice, Thinking out loud) stay exactly as they are. Memory is for the
mentor only.

## Goals

- A **Mentor** mode next to the existing two, using the same voice, visual and chat UI.
- Mentor replies are direct, mature and concrete: real options and a recommendation, not just questions.
- Long-term memory in a local database: profile, learned facts, a growth (weakness) tracker, commitments,
  session summaries.
- Memory that **scales** over years of use while keeping replies just as fast as on day one.
- Learning happens **in the background after a session**, never while the user waits for a reply.
- The user can **see, edit and delete** everything the mentor remembers.

## Non-goals

- No memory, database or learning for Speaking practice or Thinking out loud.
- No cloud, accounts, multiple users, sync or encryption.
- No reminders or notifications outside the app, no web browsing, no tool use.
- No second big model; everything runs on `qwen3.5:4b`.

## Anti-goals (would be failure even if it "works")

- A flatterer. The mentor must not just cheer; it names weaknesses honestly, with evidence, respectfully.
- Slower replies as memory grows.
- Memory the user cannot see or correct.
- Any change in behaviour of the existing two modes.
- Heavy installs or a database server running in the background.

## Constraints

- Keep it simple and light (user preference): no database server, no new Python packages.
- Local and free. Windows 11, RTX 4050 6 GB, Python 3.12, Ollama with `qwen3.5:4b` (3.3 GB).
- The 4B model is fast but limited: keep its jobs small, structured and validated.
- Personal data stays on the machine and out of git.

## Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| **SQLite (built into Python) + FTS5 word search + optional embeddings in SQLite, compared with NumPy** | Zero install, one file, scales to millions of rows; meaning search needs one small Ollama model | **Chosen** |
| JSON files | Simplest, but no search or querying; gets slow and messy as memory grows | Rejected: not scalable |
| PostgreSQL (already installed) + pgvector | Powerful, but a server always running, extra driver package, setup burden | Rejected: too heavy for one user |
| Vector database (Chroma, LanceDB) | Good meaning search, but a large extra dependency | Rejected: SQLite + NumPy does the same at this scale |

How memory reaches the model, also chosen in conversation: **the app retrieves, not the model.** Python picks
a small, fixed-size slice of memory and hands it to Qwen. Qwen never "looks things up" itself.

## Design

### 1. Mentor mode

- A third button in the mode switch: **Mentor**. Same chat, voice, visual, Stop, New and Recap.
- New system prompt `MENTOR_PROMPT` in `llm.py`: a mature, warm but frank guide.
  - Answers the actual question with concrete ideas or solutions. For decisions, gives 2–3 options and says
    which it would pick and why.
  - When the memory shows a relevant weakness or an open commitment, mentions it briefly and with evidence
    ("That's the third time the gym has slipped to next week.").
  - Ends with one clear next step or one sharp question.
  - Spoken style: 3 to 6 short sentences, plain English, no lists or markdown (it is read aloud). If the user
    asks for detail, up to about 10 sentences.
- Empty state for Mentor shows a short greeting, open commitments (if any) and a **Check in** button. Check in
  sends a hidden opening turn, and the mentor speaks first ("Welcome back. Last time you said you'd…").
  *(Builder's call on exact wording.)*
- Recap in Mentor mode uses its own recap prompt: "Key advice / Your commitments / Watch out for / Next step".

### 2. Storage

One file: `data/mentor.db` (SQLite, WAL mode). `data/` is gitignored. Backup = copy the file.

Tables:

- `meta(key PRIMARY KEY, value)`: `schema_version`, `last_consolidated`.
- `profile(key PRIMARY KEY, value, updated_at)`. Fixed keys, edited by the user: `name`, `about`
  (background), `goals`, `focus` (what they're working on now), `style` (how they want to be spoken to).
- `notes(id, kind, text, importance 1–5, created_at, last_used_at, use_count, session_id, embedding BLOB NULL,
  archived 0/1)`. `kind` ∈ `fact` (something learned about the user), `session` (session summary),
  `period` (monthly roll-up).
- `notes_fts`: FTS5 index on `notes.text` (external content, kept in sync with triggers).
- `growth(id, area, title, detail, status, evidence_count, last_seen, created_at, updated_at)`. `status` ∈
  `noticed`, `improving`, `resolved`. `area` is free text (career, health, English…).
- `commitments(id, text, due NULL, status, created_at, closed_at)`. `status` ∈ `open`, `done`, `dropped`.
- `sessions(id, started_at, ended_at, processed 0/1)` and `messages(id, session_id, role, content,
  created_at)`: raw mentor transcripts, so learning can run later and retry after a crash.

**Migrations:** `schema_version` plus an ordered list of migration functions run at startup. Future features
upgrade the file in place; old memories are never lost.

### 3. Building the context for each reply (fixed budget)

Message layout, ordered so Ollama can reuse its cache of the unchanged start between turns:

1. **System** (stable for the whole session): `MENTOR_PROMPT` + profile + active growth items (top 5 by
   `status != resolved`, then `evidence_count`, then `last_seen`) + open commitments (up to 5).
2. **History:** the last 20 turns of this session, as sent by the browser.
3. **Last user message**, with a small block in front: "Relevant memory: …" + up to 5 retrieved notes.

Budget: about **1,000 words of memory** in total, whatever the size of the database. Profile fields are
capped (about 400 words together; the UI shows a counter). Retrieved notes are cut to fit what's left.

### 4. Retrieval (hybrid, cheap)

For the user's message:

1. **Word search:** FTS5 `bm25` over non-archived notes, top 20. The query is built from the message's words
   (stop words dropped, quoted, OR-joined) so user text can't break FTS syntax.
2. **Meaning search** (only if the embedding model is available): embed the message with Ollama
   `nomic-embed-text` (~274 MB, `search_query:` / `search_document:` prefixes). Cosine similarity with NumPy
   against an in-memory matrix of all note embeddings (loaded at startup, updated on insert or delete), top 20.
   50,000 notes take only milliseconds.
3. **Merge** with reciprocal rank fusion, then a small boost for importance and recency. Take the top 5 that
   fit the budget. Update `last_used_at` and `use_count`.

If the embedding model is not installed, or Ollama's embed call fails, step 2 is skipped silently: word
search only. Notes saved without an embedding are embedded later by a backfill job once the model is
available.

`start.bat` checks for `nomic-embed-text` and pulls it if missing (one-time ~274 MB; flagged to the user as
the only new install).

### 5. Learning after a session (background)

- **A session** = one Mentor conversation on one browser connection. The server records each mentor user
  message and reply into `messages`.
- **A session ends** when the user presses New, switches away from Mentor, closes the tab, or after 10
  minutes idle.
- **Then one background job** (single worker, runs only when no reply is being generated, so it never slows
  a live reply) processes sessions with `processed = 0` and at least 2 user turns.
- **One Qwen call** with Ollama structured output (`format` = JSON schema), `think: false`. Input: the
  transcript, the current growth list with ids, and open commitments with ids. Output:
  - `summary` (2–3 sentences)
  - `facts`: [{`text`, `importance`}], at most 5 new durable facts about the user
  - `growth`: [{`id` or null, `area`, `title`, `detail`, `status`}]: new weaknesses or updates to existing
    ones, only with evidence from this session
  - `commitments_new`: [{`text`, `due`}]
  - `commitments_closed`: [{`id`, `status`: done | dropped}]
- **Strict validation:** drop entries with unknown ids, empty text or bad values; clamp lengths. A failed or
  invalid job leaves the session unprocessed for the next attempt, up to 3 tries.
- **Deduplication:** a new fact very similar to an existing one (cosine ≥ 0.9, or the same normalised text
  when there are no embeddings) bumps the existing note's importance and use count instead of adding a copy.
- On startup, unprocessed sessions from before a crash or shutdown are queued.

### 6. Consolidation (keeps it scalable)

Runs in the same background worker at most once a week (`last_consolidated`):

- Session summaries older than 30 days → one `period` note per month (one Qwen call per month); the
  originals are archived, kept in the database but out of search and prompts.
- Growth items `resolved` for more than 90 days drop out of the prompt (still visible on the Memory page).
- Raw `messages` older than 90 days whose sessions are processed are deleted (their summary remains).
  *(Builder's call; keeps the file small.)*

### 7. Memory page (UI)

- A **Memory** icon button in the top bar, visible only in Mentor mode, opens a full-height side panel in
  the existing panel style, with four tabs:
  - **Profile:** five text areas with a word counter; Save.
  - **Growth:** items grouped by status; edit title, detail and status; delete.
  - **Commitments:** open first; mark done or dropped; delete; add your own.
  - **Notes:** search box (uses the same retrieval), list with kind and date, delete.
- REST endpoints under `/api/mentor/…` (profile GET and PUT; growth, commitments and notes list, update and
  delete; notes search).

### 8. Isolation

- New module `memory.py` (the database, retrieval, context building, learning and consolidation). Only the
  Mentor code path imports or calls it.
- `server.py`: `mode == "mentor"` goes to a mentor branch; the practice and think branches are unchanged.
  No transcripts or memory are stored for them.
- UI: the Memory button, check-in and mentor empty state appear only in Mentor mode.
- Existing tests must pass unchanged.

### 9. Testing

- `memory.py`: schema and migrations, profile round trip, FTS query sanitising, hybrid ranking with fake
  embeddings, budget trimming, dedup, applying extraction results (valid and invalid JSON), consolidation
  grouping, session lifecycle.
- `llm.py`: mentor prompt and message layout (the memory block lands in the last user message, and the
  system prompt is stable within a session).
- An end-to-end smoke script (not in the test suite) against a running server: a mentor chat, end the
  session, check that facts, growth and commitments were written.

## Left to the builder

- Exact prompt wording, mentor greeting and empty-state copy.
- The exact boost formula for importance and recency.
- Visual details of the Memory panel within the existing design language.
- Idle timer value (10 minutes suggested).

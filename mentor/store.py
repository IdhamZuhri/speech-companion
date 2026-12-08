"""The mentor's long-term memory: one SQLite file with full-text search.

Only the Mentor companion uses this. Everything here is plain sqlite3 (built into Python).
"""
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

PROFILE_KEYS = ("name", "about", "goals", "focus", "style")
GROWTH_STATUS = ("noticed", "improving", "resolved")
COMMIT_STATUS = ("open", "done", "dropped")
NOTE_KINDS = ("fact", "session", "period")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class Note:
    id: int
    kind: str
    text: str
    importance: int
    created_at: str
    last_used_at: str | None
    use_count: int
    session_id: int | None
    archived: bool


_MIGRATION_1 = """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE profile (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT);
        CREATE TABLE notes (
            id INTEGER PRIMARY KEY, kind TEXT NOT NULL, text TEXT NOT NULL,
            importance INTEGER NOT NULL DEFAULT 3, created_at TEXT NOT NULL, last_used_at TEXT,
            use_count INTEGER NOT NULL DEFAULT 0, session_id INTEGER, embedding BLOB,
            archived INTEGER NOT NULL DEFAULT 0);
        CREATE VIRTUAL TABLE notes_fts USING fts5(text, content='notes', content_rowid='id',
            tokenize='porter unicode61');
        CREATE TRIGGER notes_ai AFTER INSERT ON notes BEGIN
            INSERT INTO notes_fts(rowid, text) VALUES (new.id, new.text); END;
        CREATE TRIGGER notes_ad AFTER DELETE ON notes BEGIN
            INSERT INTO notes_fts(notes_fts, rowid, text) VALUES ('delete', old.id, old.text); END;
        CREATE TRIGGER notes_au AFTER UPDATE OF text ON notes BEGIN
            INSERT INTO notes_fts(notes_fts, rowid, text) VALUES ('delete', old.id, old.text);
            INSERT INTO notes_fts(rowid, text) VALUES (new.id, new.text); END;
        CREATE TABLE growth (
            id INTEGER PRIMARY KEY, area TEXT NOT NULL, title TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL, evidence_count INTEGER NOT NULL DEFAULT 1, last_seen TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE commitments (
            id INTEGER PRIMARY KEY, text TEXT NOT NULL, due TEXT, status TEXT NOT NULL,
            created_at TEXT NOT NULL, closed_at TEXT);
        CREATE TABLE sessions (
            id INTEGER PRIMARY KEY, started_at TEXT NOT NULL, ended_at TEXT,
            processed INTEGER NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL, role TEXT NOT NULL,
            content TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE INDEX messages_session ON messages(session_id);
"""


# Version N of the database means the first N migrations (SQL scripts) have run.
# Append new ones; never edit old ones.
MIGRATIONS: list[str] = [_MIGRATION_1]


def _normalise(vec) -> bytes:
    v = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(v))
    return (v / norm if norm else v).astype(np.float32).tobytes()


class Store:
    def __init__(self, path: str | Path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        if str(path) != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
        self._migrate()

    def close(self) -> None:
        self.db.close()

    # ---------- plumbing ----------
    def _migrate(self) -> None:
        with self.lock:
            has_meta = self.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone()
            version = int(self.get_meta("schema_version") or 0) if has_meta else 0
            for i, script in enumerate(MIGRATIONS[version:], start=version + 1):
                try:  # each migration and its version bump succeed or fail together
                    self.db.executescript(f"BEGIN;\n{script}\nINSERT OR REPLACE INTO meta "
                                          f"VALUES ('schema_version', '{i}');\nCOMMIT;")
                except Exception:
                    if self.db.in_transaction:
                        self.db.execute("ROLLBACK")
                    raise

    @contextmanager
    def transaction(self):
        """Group several writes so they all happen or none do."""
        with self.lock:
            self.db.execute("BEGIN")
            try:
                yield
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            self.db.execute("COMMIT")

    def _write(self, sql: str, args=()) -> sqlite3.Cursor:
        with self.lock:
            return self.db.execute(sql, args)

    def _update(self, table: str, id: int, allowed: tuple, fields: dict, extra: dict | None = None) -> bool:
        cols = {k: v for k, v in fields.items() if k in allowed}
        cols.update(extra or {})
        if not cols:
            return self.db.execute(f"SELECT 1 FROM {table} WHERE id=?", (id,)).fetchone() is not None
        sets = ", ".join(f"{k}=?" for k in cols)
        return self._write(f"UPDATE {table} SET {sets} WHERE id=?", (*cols.values(), id)).rowcount > 0

    # ---------- meta ----------
    def get_meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self._write("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))

    # ---------- profile ----------
    def get_profile(self) -> dict[str, str]:
        rows = dict(self.db.execute("SELECT key, value FROM profile").fetchall())
        return {k: rows.get(k, "") for k in PROFILE_KEYS}

    def set_profile(self, values: dict) -> None:
        with self.lock:
            for k, v in values.items():
                if k in PROFILE_KEYS and isinstance(v, str):
                    self.db.execute("INSERT OR REPLACE INTO profile VALUES (?, ?, ?)", (k, v.strip(), now()))

    # ---------- notes ----------
    @staticmethod
    def _note(row) -> Note:
        return Note(row["id"], row["kind"], row["text"], row["importance"], row["created_at"],
                    row["last_used_at"], row["use_count"], row["session_id"], bool(row["archived"]))

    def add_note(self, kind: str, text: str, importance: int = 3, session_id: int | None = None,
                 embedding=None) -> int:
        if kind not in NOTE_KINDS:
            raise ValueError(f"unknown note kind {kind!r}")
        blob = _normalise(embedding) if embedding is not None else None
        return self._write(
            "INSERT INTO notes (kind, text, importance, created_at, session_id, embedding) VALUES (?,?,?,?,?,?)",
            (kind, text, max(1, min(5, int(importance))), now(), session_id, blob)).lastrowid

    def get_note(self, id: int) -> Note | None:
        row = self.db.execute("SELECT * FROM notes WHERE id=?", (id,)).fetchone()
        return self._note(row) if row else None

    def list_notes(self, kind: str | None = None, include_archived: bool = False,
                   limit: int = 100, offset: int = 0) -> list[Note]:
        where, args = [], []
        if kind:
            where.append("kind=?"); args.append(kind)
        if not include_archived:
            where.append("archived=0")
        sql = "SELECT * FROM notes" + (" WHERE " + " AND ".join(where) if where else "")
        sql += " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?"
        return [self._note(r) for r in self.db.execute(sql, (*args, limit, offset))]

    def update_note(self, id: int, **fields) -> bool:
        if "importance" in fields:
            fields["importance"] = max(1, min(5, int(fields["importance"])))
        if "archived" in fields:
            fields["archived"] = int(bool(fields["archived"]))
        return self._update("notes", id, ("text", "importance", "archived"), fields)

    def delete_note(self, id: int) -> bool:
        return self._write("DELETE FROM notes WHERE id=?", (id,)).rowcount > 0

    def touch_notes(self, ids: list[int]) -> None:
        with self.lock:
            for i in ids:
                self.db.execute("UPDATE notes SET last_used_at=?, use_count=use_count+1 WHERE id=?", (now(), i))

    def fts_search(self, match: str, limit: int = 20) -> list[int]:
        rows = self.db.execute(
            "SELECT n.id FROM notes_fts f JOIN notes n ON n.id = f.rowid "
            "WHERE notes_fts MATCH ? AND n.archived = 0 ORDER BY bm25(notes_fts) LIMIT ?", (match, limit))
        return [r[0] for r in rows]

    def set_embedding(self, id: int, vec) -> None:
        self._write("UPDATE notes SET embedding=? WHERE id=?", (_normalise(vec), id))

    def all_embeddings(self) -> tuple[list[int], np.ndarray]:
        rows = self.db.execute("SELECT id, embedding FROM notes WHERE embedding IS NOT NULL AND archived=0 "
                               "ORDER BY id").fetchall()
        if not rows:
            return [], np.zeros((0, 0), np.float32)
        return [r[0] for r in rows], np.vstack([np.frombuffer(r[1], np.float32) for r in rows])

    def notes_missing_embedding(self, limit: int = 50) -> list[Note]:
        rows = self.db.execute("SELECT * FROM notes WHERE embedding IS NULL AND archived=0 ORDER BY id LIMIT ?",
                               (limit,))
        return [self._note(r) for r in rows]

    # ---------- growth ----------
    @staticmethod
    def _check(value: str, allowed: tuple) -> None:
        if value not in allowed:
            raise ValueError(f"{value!r} is not one of {allowed}")

    def add_growth(self, area: str, title: str, detail: str = "", status: str = "noticed") -> int:
        self._check(status, GROWTH_STATUS)
        t = now()
        return self._write(
            "INSERT INTO growth (area, title, detail, status, last_seen, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?)", (area, title, detail, status, t, t, t)).lastrowid

    def update_growth(self, id: int, **fields) -> bool:
        if "status" in fields:
            self._check(fields["status"], GROWTH_STATUS)
        return self._update("growth", id, ("area", "title", "detail", "status", "evidence_count", "last_seen"),
                            fields, {"updated_at": now()})

    def delete_growth(self, id: int) -> bool:
        return self._write("DELETE FROM growth WHERE id=?", (id,)).rowcount > 0

    def list_growth(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM growth ORDER BY updated_at DESC, id DESC")]

    def active_growth(self, limit: int = 5) -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM growth WHERE status != 'resolved' "
            "ORDER BY evidence_count DESC, last_seen DESC, id DESC LIMIT ?", (limit,))]

    # ---------- commitments ----------
    def add_commitment(self, text: str, due: str | None = None) -> int:
        return self._write("INSERT INTO commitments (text, due, status, created_at) VALUES (?,?,'open',?)",
                           (text, due, now())).lastrowid

    def update_commitment(self, id: int, **fields) -> bool:
        extra = {}
        if "status" in fields:
            self._check(fields["status"], COMMIT_STATUS)
            extra["closed_at"] = None if fields["status"] == "open" else now()
        return self._update("commitments", id, ("text", "due", "status"), fields, extra)

    def delete_commitment(self, id: int) -> bool:
        return self._write("DELETE FROM commitments WHERE id=?", (id,)).rowcount > 0

    def list_commitments(self, status: str | None = None) -> list[dict]:
        if status:
            rows = self.db.execute("SELECT * FROM commitments WHERE status=? ORDER BY id DESC", (status,))
        else:
            rows = self.db.execute("SELECT * FROM commitments ORDER BY status='open' DESC, id DESC")
        return [dict(r) for r in rows]

    # ---------- sessions ----------
    def start_session(self) -> int:
        return self._write("INSERT INTO sessions (started_at) VALUES (?)", (now(),)).lastrowid

    def add_message(self, session_id: int, role: str, content: str) -> None:
        self._write("INSERT INTO messages (session_id, role, content, created_at) VALUES (?,?,?,?)",
                    (session_id, role, content, now()))

    def close_open_sessions(self) -> int:
        """End sessions left open by a crash or a closed console window, so they can still be learned from."""
        return self._write("UPDATE sessions SET ended_at=? WHERE ended_at IS NULL", (now(),)).rowcount

    def end_session(self, id: int) -> None:
        self._write("UPDATE sessions SET ended_at=? WHERE id=? AND ended_at IS NULL", (now(), id))

    def session_messages(self, id: int) -> list[dict]:
        return [{"role": r[0], "content": r[1]} for r in self.db.execute(
            "SELECT role, content FROM messages WHERE session_id=? ORDER BY id", (id,))]

    def pending_sessions(self, min_user_turns: int = 2, max_attempts: int = 3) -> list[int]:
        rows = self.db.execute(
            "SELECT s.id FROM sessions s WHERE s.ended_at IS NOT NULL AND s.processed=0 AND s.attempts < ? "
            "AND (SELECT COUNT(*) FROM messages m WHERE m.session_id=s.id AND m.role='user') >= ? "
            "ORDER BY s.id", (max_attempts, min_user_turns))
        return [r[0] for r in rows]

    def mark_processed(self, id: int) -> None:
        self._write("UPDATE sessions SET processed=1 WHERE id=?", (id,))

    def record_attempt(self, id: int) -> int:
        with self.lock:
            self.db.execute("UPDATE sessions SET attempts=attempts+1 WHERE id=?", (id,))
            return self.db.execute("SELECT attempts FROM sessions WHERE id=?", (id,)).fetchone()[0]

    def prune_messages(self, older_than_days: int = 90) -> int:
        cutoff = (datetime.now() - timedelta(days=older_than_days)).isoformat(timespec="seconds")
        return self._write(
            "DELETE FROM messages WHERE created_at < ? AND session_id IN (SELECT id FROM sessions WHERE processed=1)",
            (cutoff,)).rowcount

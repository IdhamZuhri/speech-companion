"""The Mentor companion's runtime: one memory session per browser connection, plus a background learner.

The learner only works while no reply is being generated, so learning never slows down a live answer.
"""
import asyncio
import logging
import time
from datetime import datetime

from llm import CHECK_IN
from mentor.context import build_mentor_messages, mentor_system_prompt
from mentor.learn import CompleteJson, Embed, backfill_embeddings, consolidate, process_session
from mentor.search import VectorIndex, rank_notes
from mentor.store import Store

log = logging.getLogger("companion.mentor")

WORKER_TICK = 60  # seconds between background passes when nothing wakes the worker


class MentorService:
    def __init__(self, store: Store, index: VectorIndex, complete_json: CompleteJson, embed: Embed,
                 idle_seconds: float = 600):
        self.store, self.index = store, index
        self.complete_json, self.embed = complete_json, embed
        self.idle_seconds = idle_seconds
        self.sessions: dict[str, dict] = {}  # conn_id -> {"id", "system", "last"}
        self.busy = 0
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None

    # ---------- live conversation ----------
    def _session(self, conn_id: str) -> dict:
        s = self.sessions.get(conn_id)
        if s is None:
            # The system prompt is fixed for the whole session so Ollama can reuse its cache between turns.
            s = {"id": self.store.start_session(), "system": mentor_system_prompt(self.store)}
            self.sessions[conn_id] = s
        s["last"] = time.monotonic()
        return s

    async def prepare_turn(self, conn_id: str, history: list[dict]) -> list[dict]:
        s = self._session(conn_id)
        last = history[-1] if history else None
        notes = []
        if last and last.get("role") == "user" and isinstance(last.get("content"), str):
            text = last["content"]
            self.store.add_message(s["id"], "user", text)
            if text != CHECK_IN:
                vecs = await self.embed([text], "query")
                notes = rank_notes(self.store, self.index, text, vecs[0] if vecs is not None else None)
        return build_mentor_messages(s["system"], history, notes)

    def record_reply(self, conn_id: str, text: str) -> None:
        s = self.sessions.get(conn_id)
        if s and text.strip():
            self.store.add_message(s["id"], "assistant", text)
            s["last"] = time.monotonic()

    def end(self, conn_id: str) -> None:
        s = self.sessions.pop(conn_id, None)
        if s:
            self.store.end_session(s["id"])
            self._wake.set()

    def reply_started(self) -> None:
        self.busy += 1

    def reply_finished(self) -> None:
        self.busy = max(0, self.busy - 1)
        if not self.busy:
            self._wake.set()

    # ---------- background learning ----------
    async def run_once(self) -> None:
        """One pass of background work. Does nothing while a reply is being generated."""
        if self.busy:
            return
        try:
            now = time.monotonic()
            for conn_id in [c for c, s in self.sessions.items() if now - s["last"] >= self.idle_seconds]:
                self.end(conn_id)
            for session_id in self.store.pending_sessions():
                if self.busy:
                    return
                await process_session(self.store, self.index, session_id, self.complete_json, self.embed)
            if not self.busy:
                await backfill_embeddings(self.store, self.index, self.embed)
            if not self.busy:
                await consolidate(self.store, self.index, self.complete_json, self.embed, datetime.now())
        except Exception:  # the learner must never take the app down
            log.exception("Mentor background work failed")

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.wait_for(self._wake.wait(), WORKER_TICK)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()
            while self.busy:
                await asyncio.sleep(1)
            await self.run_once()

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        for conn_id in list(self.sessions):
            self.end(conn_id)
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

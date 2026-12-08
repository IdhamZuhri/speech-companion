"""Finding the few memories that matter for a message: word search + meaning search, fused."""
import re
from datetime import datetime, timedelta

import numpy as np

from mentor.store import Note, Store

STOP_WORDS = frozenset("""
about above after again against all also and any are aren't because been before being below between both
but can can't cannot could did didn't does doesn't doing don't down during each few for from further had
hadn't has hasn't have haven't having her here hers herself him himself his how i'm i've into isn't it's its
itself just let's me more most much must my myself nor not now off once only other ought our ours ourselves
out over own same she should so some such than that that's the their theirs them themselves then there
there's these they they're this those through too under until very was wasn't were weren't what what's
when where which while who whom why will with won't would you you're your yours yourself yourselves
really thing things want get got make made know think like
""".split())
MAX_TERMS = 12


def fts_query(text: str) -> str | None:
    """Turn free text into a safe FTS5 query: each meaningful word quoted, joined with OR."""
    terms: list[str] = []
    for word in re.findall(r"[a-z0-9']+", text.lower()):
        word = word.strip("'")
        if len(word) < 3 or word in STOP_WORDS or word in terms:
            continue
        terms.append(word)
        if len(terms) == MAX_TERMS:
            break
    return " OR ".join(f'"{t}"' for t in terms) or None


class VectorIndex:
    """All note embeddings in memory as one normalised matrix; cosine search is a single matrix product."""

    def __init__(self):
        self.ids: list[int] = []
        self.matrix = np.zeros((0, 0), np.float32)

    def __len__(self) -> int:
        return len(self.ids)

    @staticmethod
    def _norm(vec) -> np.ndarray:
        v = np.asarray(vec, np.float32).ravel()
        n = float(np.linalg.norm(v))
        return v / n if n else v

    def load(self, store: Store) -> None:
        self.ids, self.matrix = store.all_embeddings()

    def add(self, id: int, vec) -> None:
        v = self._norm(vec)
        if id in self.ids:
            self.remove(id)
        if len(self.ids) and self.matrix.shape[1] != v.shape[0]:
            return  # different embedding model; ignore rather than crash
        self.matrix = v[None, :] if not self.ids else np.vstack([self.matrix, v])
        self.ids.append(id)

    def remove(self, id: int) -> None:
        if id not in self.ids:
            return
        i = self.ids.index(id)
        self.ids.pop(i)
        self.matrix = np.delete(self.matrix, i, axis=0)

    def search(self, vec, k: int = 20) -> list[tuple[int, float]]:
        if not self.ids:
            return []
        v = self._norm(vec)
        if v.shape[0] != self.matrix.shape[1]:
            return []
        scores = self.matrix @ v
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]

    def most_similar(self, vec) -> tuple[int, float] | None:
        hits = self.search(vec, k=1)
        return hits[0] if hits else None


def fuse(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion: items ranked well by several searches rise to the top."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, id in enumerate(ranking):
            scores[id] = scores.get(id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def _boost(note: Note, recent_cutoff: str) -> float:
    factor = 1 + 0.1 * (note.importance - 3)
    return factor * (1.1 if note.created_at >= recent_cutoff else 1.0)


def rank_notes(store: Store, index: VectorIndex, text: str, query_vec, limit: int = 5) -> list[Note]:
    rankings: list[list[int]] = []
    match = fts_query(text)
    if match:
        rankings.append(store.fts_search(match, limit=20))
    if query_vec is not None:
        rankings.append([i for i, _ in index.search(query_vec, k=20)])
    scores = fuse(rankings)
    if not scores:
        return []
    cutoff = (datetime.now() - timedelta(days=30)).isoformat(timespec="seconds")
    notes = [n for n in (store.get_note(i) for i in scores) if n and not n.archived]
    notes.sort(key=lambda n: scores[n.id] * _boost(n, cutoff), reverse=True)
    notes = notes[:limit]
    store.touch_notes([n.id for n in notes])
    return notes

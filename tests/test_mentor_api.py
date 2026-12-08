import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mentor.api import get_service, router
from mentor.search import VectorIndex
from mentor.service import MentorService
from mentor.store import PROFILE_KEYS, Store


async def no_embed(texts, kind):
    return None


async def no_llm(messages, schema):
    return {}


@pytest.fixture
def ctx():
    store = Store(":memory:")
    svc = MentorService(store, VectorIndex(), no_llm, no_embed)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_service] = lambda: svc
    yield TestClient(app), svc
    store.close()


def test_profile_put_get(ctx):
    client, _ = ctx
    assert client.get("/api/mentor/profile").json() == {k: "" for k in PROFILE_KEYS}
    r = client.put("/api/mentor/profile", json={"name": "Idham", "goals": "Lead a team", "hack": "x"})
    assert r.status_code == 200
    data = client.get("/api/mentor/profile").json()
    assert data["name"] == "Idham" and data["goals"] == "Lead a team" and "hack" not in data


def test_growth_list_patch_delete(ctx):
    client, svc = ctx
    g = svc.store.add_growth("health", "Skips gym")
    assert client.get("/api/mentor/growth").json()[0]["title"] == "Skips gym"
    assert client.patch(f"/api/mentor/growth/{g}", json={"status": "improving"}).status_code == 200
    assert svc.store.list_growth()[0]["status"] == "improving"
    assert client.delete(f"/api/mentor/growth/{g}").status_code == 200
    assert client.get("/api/mentor/growth").json() == []


def test_growth_patch_bad_status_422(ctx):
    client, svc = ctx
    g = svc.store.add_growth("health", "Skips gym")
    assert client.patch(f"/api/mentor/growth/{g}", json={"status": "great"}).status_code == 422


def test_commitments_crud(ctx):
    client, _ = ctx
    r = client.post("/api/mentor/commitments", json={"text": "Gym 3x", "due": "2026-12-15"})
    cid = r.json()["id"]
    assert [c["text"] for c in client.get("/api/mentor/commitments?status=open").json()] == ["Gym 3x"]
    assert client.patch(f"/api/mentor/commitments/{cid}", json={"status": "done"}).status_code == 200
    assert client.get("/api/mentor/commitments?status=open").json() == []
    assert client.delete(f"/api/mentor/commitments/{cid}").status_code == 200
    assert client.get("/api/mentor/commitments").json() == []


def test_commitment_empty_text_rejected(ctx):
    client, _ = ctx
    assert client.post("/api/mentor/commitments", json={"text": "  "}).status_code == 422


def test_notes_search_and_delete(ctx):
    client, svc = ctx
    a = svc.store.add_note("fact", "Gym membership paid until June", embedding=np.ones(3))
    svc.index.add(a, np.ones(3))
    svc.store.add_note("fact", "Likes coffee")
    assert len(client.get("/api/mentor/notes").json()) == 2
    found = client.get("/api/mentor/notes?q=gym").json()
    assert [n["id"] for n in found] == [a] and set(found[0]) == {"id", "kind", "text", "importance", "created_at"}
    assert svc.store.get_note(a).use_count == 0  # browsing memory doesn't count as using it
    assert client.delete(f"/api/mentor/notes/{a}").status_code == 200
    assert len(svc.index) == 0
    assert client.get("/api/mentor/notes?q=gym").json() == []


def test_unknown_id_404(ctx):
    client, _ = ctx
    assert client.patch("/api/mentor/growth/99", json={"status": "resolved"}).status_code == 404
    assert client.delete("/api/mentor/growth/99").status_code == 404
    assert client.patch("/api/mentor/commitments/99", json={"status": "done"}).status_code == 404
    assert client.delete("/api/mentor/notes/99").status_code == 404


def test_unavailable_memory_returns_503():
    from mentor.api import provide

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_service] = provide(None)
    r = TestClient(app).get("/api/mentor/profile")
    assert r.status_code == 503 and "Mentor memory" in r.json()["detail"]

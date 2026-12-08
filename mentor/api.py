"""REST endpoints behind the Memory panel: see, edit and delete everything the mentor remembers."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, field_validator

from mentor.search import fts_query
from mentor.service import MentorService

router = APIRouter(prefix="/api/mentor")


def get_service() -> MentorService:  # replaced by the server (and by tests) via dependency_overrides
    raise RuntimeError("Mentor service is not configured")


def provide(service: MentorService | None):
    """The dependency override the server installs. None means the memory file couldn't be opened."""
    def dependency() -> MentorService:
        if service is None:
            raise HTTPException(503, "Mentor memory is unavailable. Check data/mentor.db and the server log.")
        return service
    return dependency


class GrowthPatch(BaseModel):
    area: str | None = None
    title: str | None = None
    detail: str | None = None
    status: str | None = None


class CommitmentIn(BaseModel):
    text: str
    due: str | None = None

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text is required")
        return v.strip()


class CommitmentPatch(BaseModel):
    text: str | None = None
    due: str | None = None
    status: str | None = None


def _found(ok: bool) -> dict:
    if not ok:
        raise HTTPException(404, "Not found")
    return {"ok": True}


def _apply(update, id: int, body: BaseModel) -> dict:
    try:
        return _found(update(id, **body.model_dump(exclude_none=True)))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@router.get("/profile")
def get_profile(svc: MentorService = Depends(get_service)):
    return svc.store.get_profile()


@router.put("/profile")
def put_profile(values: dict[str, str], svc: MentorService = Depends(get_service)):
    svc.store.set_profile(values)
    return svc.store.get_profile()


@router.get("/growth")
def list_growth(svc: MentorService = Depends(get_service)):
    return svc.store.list_growth()


@router.patch("/growth/{id}")
def patch_growth(id: int, body: GrowthPatch, svc: MentorService = Depends(get_service)):
    return _apply(svc.store.update_growth, id, body)


@router.delete("/growth/{id}")
def delete_growth(id: int, svc: MentorService = Depends(get_service)):
    return _found(svc.store.delete_growth(id))


@router.get("/commitments")
def list_commitments(status: str | None = None, svc: MentorService = Depends(get_service)):
    return svc.store.list_commitments(status)


@router.post("/commitments")
def add_commitment(body: CommitmentIn, svc: MentorService = Depends(get_service)):
    return {"id": svc.store.add_commitment(body.text, body.due)}


@router.patch("/commitments/{id}")
def patch_commitment(id: int, body: CommitmentPatch, svc: MentorService = Depends(get_service)):
    return _apply(svc.store.update_commitment, id, body)


@router.delete("/commitments/{id}")
def delete_commitment(id: int, svc: MentorService = Depends(get_service)):
    return _found(svc.store.delete_commitment(id))


@router.get("/notes")
def list_notes(q: str = "", limit: int = 50, svc: MentorService = Depends(get_service)):
    limit = max(1, min(200, limit))
    if q.strip():
        match = fts_query(q)
        notes = [svc.store.get_note(i) for i in svc.store.fts_search(match, limit)] if match else []
    else:
        notes = svc.store.list_notes(limit=limit)
    return [{"id": n.id, "kind": n.kind, "text": n.text, "importance": n.importance, "created_at": n.created_at}
            for n in notes if n]


@router.delete("/notes/{id}")
def delete_note(id: int, svc: MentorService = Depends(get_service)):
    result = _found(svc.store.delete_note(id))
    svc.index.remove(id)
    return result

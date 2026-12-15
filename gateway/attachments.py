"""Routes pieces jointes : envoi (202 + traitement en arriere-plan), statut, nouvelle analyse, suppression."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel

from gateway.pipeline import SINGLE_METHODS
from ingest import jobs
from ingest.jobs import AttachmentError, Ctx, compose, resolve  # noqa: F401  (utilises par gateway.main)

router = APIRouter(prefix="/api/attachments", tags=["attachments"])


def parse_method(method: Optional[str]) -> tuple[str, Optional[str]]:
    if method in (None, "", "policy"):
        return "policy", None
    if method == "all_comparison":
        return "compare", None
    if method in SINGLE_METHODS:
        return "single", method
    raise HTTPException(422, f"method inconnue : {method!r}")


@router.get("/config")
async def config(app_id: Optional[str] = None):
    c = jobs.cfg_for(app_id or None)
    return {k: c[k] for k in ("allowed", "max_files", "max_size_mb", "on_block")}


@router.post("", status_code=202)
async def upload(file: UploadFile = File(...), app_id: Optional[str] = Form(None), method: Optional[str] = Form(None),
                 x_app_id: Optional[str] = Header(None)):
    app = (x_app_id or app_id or "").strip() or None
    mode, meth = parse_method(method)
    limit, buf = jobs.cfg_for(app)["max_size_mb"] * 1024 * 1024, bytearray()
    while chunk := await file.read(1024 * 1024):                   # lecture bornee : jamais plus que la limite en RAM
        buf += chunk
        if len(buf) > limit:
            raise HTTPException(413, f"fichier trop volumineux (max {jobs.cfg_for(app)['max_size_mb']} Mo)")
    if not buf:
        raise HTTPException(422, "fichier vide")
    att = jobs.submit(file.filename or "fichier", bytes(buf), app, mode, meth)
    return jobs.view(att)


def _get(att_id: str) -> jobs.Attachment:
    att = jobs.get(att_id)
    if att is None:
        raise HTTPException(404, "piece jointe introuvable ou expiree")
    return att


@router.get("/{att_id}")
async def status(att_id: str):
    return jobs.view(_get(att_id))


class Rescan(BaseModel):
    app_id: Optional[str] = None
    method: Optional[str] = None


@router.post("/{att_id}/rescan", status_code=202)
async def rescan(att_id: str, body: Rescan):
    mode, meth = parse_method(body.method)
    try:
        jobs.rescan(_get(att_id), (body.app_id or "").strip() or None, mode, meth)
    except AttachmentError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    return jobs.view(_get(att_id))


@router.delete("/{att_id}")
async def delete(att_id: str):
    return {"deleted": jobs.remove(att_id)}
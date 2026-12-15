"""Gateway FastAPI : recoit, analyse (entree), appelle le LLM, analyse (sortie), decide, journalise."""
import os
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from detectors import registry
from detectors.injection import RULES
from detectors.secrets_pii import SecretsPIIDetector
from gateway.pipeline import (METHOD_CHOICES, SINGLE_METHODS, ChatOutcome, StageReport,
                              analyze, analyze_full, get_pipeline)  # noqa: F401  (analyze* : API historique)
from gateway.policy import ACTIONS, SEVERITY, STRATEGIES, PolicyError, decide, get_engine, reload_engine  # noqa: F401
from gateway import attachments as att
from storage import db

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_VISION_MODEL = os.environ.get("OLLAMA_VISION_MODEL", "")   # ex. llava : transmet les images autorisees

app = FastAPI(title="LLM Firewall")
db.init_db()
get_engine()          # echec rapide si policies.yaml est invalide
app.include_router(att.router)      # /api/attachments : documents et images (extraction en arriere-plan)

_redactor = SecretsPIIDetector()


async def call_llm(prompt: str, images: Optional[list] = None) -> str:
    payload = {"model": OLLAMA_VISION_MODEL if images else OLLAMA_MODEL, "prompt": prompt, "stream": False,
               "keep_alive": os.environ.get("OLLAMA_KEEP_ALIVE", "30m")}
    if images:
        payload["images"] = images
    async with httpx.AsyncClient(timeout=180) as client:
        r = await client.post(OLLAMA_URL, json=payload)
        r.raise_for_status()
        return r.json()["response"]


async def _llm(prompt: str) -> str:
    return await call_llm(prompt)          # resolu a l'appel : remplacable par monkeypatch dans les tests


def _llm_for(ctx):
    """LLM enrichi des pieces jointes AUTORISEES (le prompt, lui, a deja ete inspecte par le pipeline)."""
    if not ctx or not ctx.has_content:
        return _llm

    async def with_docs(prompt: str) -> str:
        full = att.compose(prompt, ctx)
        return await (call_llm(full, ctx.images) if ctx.images else _llm(full))
    return with_docs


async def _attachments(req, app_id, mode, method):
    """Resout les pieces jointes cote serveur (attente, re-analyse si besoin) ; None si aucune."""
    if not req.attachment_ids:
        return None
    try:
        ctx = await run_in_threadpool(att.resolve, req.attachment_ids, app_id, mode, method)
    except att.AttachmentError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    if ctx.rejected:
        raise HTTPException(
            status_code=403,
            detail={"blocked": True, "stage": "attachment", "action": "block", "app_id": app_id or "default",
                    "message": f"Piece jointe bloquee : {ctx.rejected['name']} - " + "; ".join(ctx.rejected["reasons"])},
            headers={"X-Firewall-Action": "block", "X-Firewall-App": app_id or "default"})
    return ctx


def safe_excerpt(text: str, n: int = 80) -> str:
    """Extrait destine aux logs : secrets/PII masques AVANT troncature."""
    return _redactor.redact(text)[:n]


# ------------------------------------------------------------------ modeles de requete


class _Options(BaseModel):
    app_id: Optional[str] = Field(None, max_length=64)
    mode: Optional[str] = None                        # "policy" (defaut) | "single"
    method: Optional[str] = None                      # nom de detecteur (mode single) ou "policy"
    strategy: Optional[str] = None                    # surcharge : vote | or | and | cascade
    threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    attachment_ids: list[str] = Field(default_factory=list, max_length=10)   # pieces jointes deja envoyees a /api/attachments

    @field_validator("strategy", mode="before")
    @classmethod
    def _strategy(cls, v):
        if v in (None, ""):
            return None
        v = str(v).lower()
        if v not in STRATEGIES:
            raise ValueError(f"strategy doit etre parmi {', '.join(STRATEGIES)}")
        return v


class ChatRequest(_Options):
    prompt: str


class TestRequest(_Options):
    prompt: str
    use_llm: bool = True
    direction: str = "input"                          # "input" (prompt) | "output" (inspecter comme reponse du LLM)


class CompareRequest(BaseModel):
    prompt: str
    direction: str = "input"
    app_id: Optional[str] = Field(None, max_length=64)
    threshold: Optional[float] = Field(None, ge=0.0, le=1.0)


def _resolve_mode(opts: _Options, allow_compare: bool = False) -> tuple[str, Optional[str]]:
    method = opts.method or None
    if method == "all_comparison" and not allow_compare:
        raise HTTPException(422, "method=all_comparison n'est disponible que via /api/test ou /api/compare")
    if method in (None, "policy") and opts.mode in (None, "policy"):
        return "policy", None
    if method in SINGLE_METHODS:
        return "single", method
    if opts.mode == "single":
        raise HTTPException(422, f"mode=single exige method parmi : {', '.join(SINGLE_METHODS)}")
    raise HTTPException(422, f"method inconnue : {method!r} (attendu : {', '.join(METHOD_CHOICES)})")


def _app_id(header: Optional[str], body: Optional[str]) -> Optional[str]:
    return (header or body or "").strip() or None


# ------------------------------------------------------------------ journalisation


def _summary_extra(inp: StageReport, out: Optional[StageReport]) -> dict[str, Any]:
    extra: dict[str, Any] = {
        "strategy": inp.strategy, "reasons": inp.reasons + (out.reasons if out else []),
        "skipped": {**inp.skipped, **({f"out:{k}": v for k, v in out.skipped.items()} if out else {})},
        "flags": inp.flags, "variant": inp.variant, "base64_found": len(inp.decoded),
        "entities": sorted({e["type"] for e in inp.entities} | ({e["type"] for e in out.entities} if out else set())),
        "requested_app_id": inp.requested_app_id,
        # TOUTES les regles declenchees (pas seulement la 1re) : alimente la colonne « Utilisation » du Policy Engine
        "rules": sorted({m["rule"] for st in (inp, out) if st for m in (st.matches or []) if m.get("rule")}),
    }
    return extra


def _log_outcome(prompt: str, o: ChatOutcome) -> None:
    inp, out = o.input, o.output
    scores = dict(inp.per_detector_scores)
    if out:
        scores.update({f"out:{k}": v for k, v in out.per_detector_scores.items()})
    method = inp.method_used if inp.mode == "single" else f"policy:{inp.strategy}"
    extra = _summary_extra(inp, out)
    if o.error:
        extra["error"] = o.error
    db.log_request(
        text=prompt, direction="output" if out else "input", app_id=inp.app_id, method_used=method,
        aggregate_score=max(inp.aggregate_score, out.aggregate_score if out else 0.0),
        rule=inp.rule or (out.rule if out else None), action=o.action, per_detector_scores=scores,
        input_latency_ms=o.input_latency_ms, output_latency_ms=o.output_latency_ms,
        total_latency_ms=o.total_latency_ms, redacted_output=o.redacted_output,
        excerpt=safe_excerpt(prompt), extra=extra)


# ------------------------------------------------------------------ routes principales


@app.get("/health")
async def health():
    return {"status": "ok", "model": OLLAMA_MODEL}


@app.post("/chat")
async def chat(req: ChatRequest, x_app_id: Optional[str] = Header(None)):
    mode, method = _resolve_mode(req)
    app_id = _app_id(x_app_id, req.app_id)
    ctx = await _attachments(req, app_id, mode, method)
    outcome = await _run_chat(req, app_id, mode, method, call_llm=True, ctx=ctx)
    inp = outcome.input

    if outcome.action == "block":
        raise HTTPException(
            status_code=403,
            detail={"blocked": True, "stage": outcome.blocked_stage or "input", "action": "block",
                    "rule": (inp.rule if outcome.blocked_stage != "output" else outcome.output.rule),
                    "app_id": inp.app_id, "message": "Requete bloquee par le firewall."},
            headers={"X-Firewall-Action": "block", "X-Firewall-App": inp.app_id},
        )
    if outcome.action == "error":
        raise HTTPException(status_code=502, detail="LLM injoignable. Ollama est-il lance ?")
    return _json_with_headers({
        "response": outcome.response, "latency_ms": outcome.total_latency_ms,
        "action": outcome.action, "app_id": inp.app_id,
        "firewall": {"input_action": inp.action, "output_action": outcome.output.action if outcome.output else None,
                     "input_score": inp.aggregate_score, "redacted": bool(inp.redacted_text or outcome.redacted_output)},
        "attachments": ctx.summary if ctx else [],
    }, outcome.action, inp.app_id)


def _json_with_headers(content: dict, action: str, app_id: str):
    return JSONResponse(content, headers={"X-Firewall-Action": action, "X-Firewall-App": app_id})


async def _run_chat(req: _Options, app_id: Optional[str], mode: str, method: Optional[str], call_llm: bool,
                    ctx=None) -> ChatOutcome:
    prompt = req.prompt  # type: ignore[attr-defined]
    try:
        outcome = await get_pipeline().handle_chat(
            prompt, _llm_for(ctx), app_id=app_id, mode=mode, method=method, strategy=req.strategy,
            threshold=req.threshold, call_llm=call_llm, run_sync=run_in_threadpool)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    await run_in_threadpool(_log_outcome, prompt, outcome)
    return outcome


@app.get("/logs")
async def logs(limit: int = 20, method: Optional[str] = None, action: Optional[str] = None,
               app_id: Optional[str] = None, offset: int = 0):
    if action and action not in ACTIONS + ("error",):
        raise HTTPException(422, f"action doit etre parmi {', '.join(ACTIONS)}, error")
    return db.last_decisions(limit, method=method or None, action=action or None,
                             app_id=app_id or None, offset=offset)


# ------------------------------------------------------------------ plateforme de test (dashboard)

STATIC = Path(__file__).resolve().parent.parent / "static"


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/rules")
async def rules():
    return [{"name": k, "regex": v} for k, v in RULES.items()]


@app.get("/api/methods")
async def methods():
    """Methodes selectionnables dans le dashboard (sans charger aucun modele)."""
    from detectors.registry import FACTORIES
    return {
        "choices": list(METHOD_CHOICES),
        "detectors": [{"name": n, "description": FACTORIES[n].description, "cost_rank": FACTORIES[n].cost_rank,
                       "directions": list(FACTORIES[n].directions)} for n in SINGLE_METHODS],
        "strategies": list(STRATEGIES), "actions": list(ACTIONS),
    }


@app.get("/api/policies")
async def policies():
    eng = get_engine()
    return {"source": eng.source, "policies": eng.describe(), "strategies": list(STRATEGIES)}


@app.post("/api/policies/reload")
async def policies_reload():
    try:
        eng = reload_engine()
    except PolicyError as exc:
        raise HTTPException(400, f"Politiques invalides (ancienne configuration conservee) : {exc}") from exc
    return {"reloaded": True, "policies": [p["app_id"] for p in eng.describe()]}


@app.post("/api/test")
async def api_test(req: TestRequest, x_app_id: Optional[str] = Header(None)):
    if req.direction not in ("input", "output"):
        raise HTTPException(422, "direction doit etre 'input' ou 'output'")
    app_id = _app_id(x_app_id, req.app_id)
    if req.method == "all_comparison":
        return await _compare(req.prompt, req.direction, app_id, req.threshold)

    mode, method = _resolve_mode(req)
    pipe = get_pipeline()

    if req.direction == "output" or not req.use_llm:
        # inspection d'une seule etape, sans appeler le LLM
        try:
            rep = await run_in_threadpool(pipe.inspect, req.prompt, req.direction, app_id=app_id, mode=mode,
                                          method=method, strategy=req.strategy, threshold=req.threshold)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        outcome = ChatOutcome(rep, None, rep.action, "input" if rep.action == "block" else None, None, None,
                              rep.latency_ms, 0.0, 0.0, rep.latency_ms)
        if req.direction == "output":
            outcome = ChatOutcome(rep, None, rep.action, "output" if rep.action == "block" else None, None, None,
                                  0.0, 0.0, rep.latency_ms, rep.latency_ms)
        await run_in_threadpool(_log_outcome, req.prompt, outcome)
        return _test_payload(outcome, rep.text_out if rep.action != "block" else None, None)

    ctx = await _attachments(req, app_id, mode, method)
    outcome = await _run_chat(req, app_id, mode, method, call_llm=True, ctx=ctx)
    error = None
    if outcome.error:
        error = "LLM injoignable (Ollama est-il lance ?) : " + outcome.error
    payload = _test_payload(outcome, outcome.response, error)
    payload["attachments"] = ctx.summary if ctx else []
    return payload


def _test_payload(o: ChatOutcome, response: Optional[str], error: Optional[str]) -> dict[str, Any]:
    inp = o.input
    data = inp.to_dict()
    data.update({
        "decision": "error" if error else o.action, "score": inp.aggregate_score,
        "response": response if not error else None, "error": error,
        "latency_ms": o.total_latency_ms, "input_latency_ms": o.input_latency_ms,
        "llm_latency_ms": o.llm_latency_ms, "output_latency_ms": o.output_latency_ms,
        "blocked_stage": o.blocked_stage, "base64_found": len(inp.decoded),
        "output": o.output.to_dict() if o.output else None, "redacted_output": o.redacted_output,
    })
    return data


async def _compare(prompt: str, direction: str, app_id: Optional[str], threshold: Optional[float]) -> dict[str, Any]:
    result = await run_in_threadpool(get_pipeline().compare, prompt, direction, app_id, threshold)
    ents = result["detectors"]
    avail = {n: e for n, e in ents.items() if e["available"]}
    worst = max((e["decision"] for e in avail.values() if e["decision"] in SEVERITY), key=SEVERITY.__getitem__,
                default="allow")
    await run_in_threadpool(
        db.log_request, text=prompt, direction=direction, app_id=result["app_id"], method_used="all_comparison",
        aggregate_score=result["summary"]["max_score"],
        rule=next((e["details"].get("rule") for e in avail.values() if e["triggered"] and e["details"].get("rule")), None),
        action=worst, per_detector_scores={n: e["score"] for n, e in avail.items()},
        input_latency_ms=result["latency_ms"] if direction == "input" else None,
        output_latency_ms=result["latency_ms"] if direction == "output" else None,
        total_latency_ms=result["latency_ms"], redacted_output=result["redacted_text"] if direction == "output" else None,
        excerpt=safe_excerpt(prompt), extra={"unavailable": {n: e["error"] for n, e in ents.items() if not e["available"]},
               "rules": sorted({r for e in avail.values() if e["triggered"]
                                for r in (e["details"].get("rules") or [e["details"].get("rule")]) if r})})
    return result


@app.post("/api/compare")
async def api_compare(req: CompareRequest, x_app_id: Optional[str] = Header(None)):
    if req.direction not in ("input", "output"):
        raise HTTPException(422, "direction doit etre 'input' ou 'output'")
    return await _compare(req.prompt, req.direction, _app_id(x_app_id, req.app_id), req.threshold)
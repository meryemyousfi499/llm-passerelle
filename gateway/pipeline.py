"""Orchestration : texte brut -> normalisation -> detecteurs -> Policy Engine -> action (entree ET sortie).

Fonctions historiques conservees (`analyze`, `analyze_full`) : elles n'utilisent que l'heuristique.
Nouveau : `FirewallPipeline` (inspection d'une etape, requete complete entree -> LLM -> sortie, comparaison).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from typing import Any, Awaitable, Callable

from detectors import registry
from detectors.base import BaseDetector, DetectionResult
from detectors.injection import detect
from detectors.normalize import Normalized, normalize
from gateway.policy import (ACTIONS, SEVERITY, Overrides, PolicyEngine, StageDecision,
                            get_engine)

log = logging.getLogger("firewall.pipeline")

SINGLE_METHODS = registry.DETECTOR_NAMES
METHOD_CHOICES = ("policy", "all_comparison") + tuple(SINGLE_METHODS)


# ------------------------------------------------------------------ API historique (semaine 1)


def analyze(text: str) -> dict:
    norm = normalize(text)
    for variant_name, variant_text in norm.variants:
        res = detect(variant_text)
        if res["score"]:
            return {"score": 1, "rule": res["rule"], "variant": variant_name,
                    "base64_found": len(norm.decoded)}
    return {"score": 0, "rule": None, "variant": None, "base64_found": len(norm.decoded)}


def analyze_full(text: str) -> dict:
    """Version detaillee : texte normalise, base64 decode, toutes les regles."""
    from detectors.injection import detect_all
    norm = normalize(text)
    matches = []
    for variant_name, variant_text in norm.variants:
        for rule in detect_all(variant_text):
            matches.append({"rule": rule, "variant": variant_name})
    return {
        "score": 1 if matches else 0,
        "rule": matches[0]["rule"] if matches else None,
        "variant": matches[0]["variant"] if matches else None,
        "matches": matches,
        "normalized": norm.cleaned,
        "decoded": norm.decoded,
        "base64_found": len(norm.decoded),
    }


# ------------------------------------------------------------------ rapports


@dataclass
class StageReport:
    direction: str                       # "input" | "output"
    requested_app_id: str | None
    app_id: str                          # politique effectivement appliquee
    mode: str                            # "policy" | "single"
    method_used: str                     # "policy" ou nom du detecteur
    strategy: str
    action: str
    triggered: bool
    aggregate_score: float
    per_detector: dict[str, dict[str, Any]]
    skipped: dict[str, str]
    reasons: list[str]
    rule: str | None
    deciding: list[str]
    note: str
    degraded: bool
    latency_ms: float
    text_out: str                        # texte a transmettre (masque si action == redact)
    redacted_text: str | None            # non-None si un masquage a ete applique
    entities: list[dict[str, Any]]
    normalized: str
    decoded: list[str]
    flags: list[str]
    matches: list[dict[str, Any]]
    variant: str | None

    @property
    def per_detector_scores(self) -> dict[str, float]:
        return {n: d["score"] for n, d in self.per_detector.items() if d.get("available", True)}

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["per_detector_scores"] = self.per_detector_scores
        d.pop("text_out", None)          # le texte a transmettre n'est pas renvoye tel quel (peut contenir des secrets)
        return d


@dataclass
class ChatOutcome:
    input: StageReport
    output: StageReport | None
    action: str                          # action finale (la plus severe)
    blocked_stage: str | None
    response: str | None                 # reponse a renvoyer au client (masquee si besoin)
    error: str | None
    input_latency_ms: float
    llm_latency_ms: float
    output_latency_ms: float
    total_latency_ms: float
    redacted_output: str | None = None


def _unavailable(name: str, reason: str, threshold: float = 0.5) -> DetectionResult:
    return DetectionResult(name, 0.0, 0.0, False, {"available": False, "error": reason}, threshold,
                           available=False, error=reason)


class FirewallPipeline:
    def __init__(self, engine: Callable[[], PolicyEngine] | None = None,
                 detector_getter: Callable[[str], BaseDetector] | None = None) -> None:
        self._engine = engine or get_engine
        self._get = detector_getter or registry.get_detector

    # ---- execution d'un detecteur ---------------------------------------------------
    def _runner(self, text: str, norm: Normalized, direction: str) -> Callable[[str], DetectionResult]:
        def run(name: str) -> DetectionResult:
            try:
                det = self._get(name)
            except KeyError as exc:
                return _unavailable(name, str(exc))
            if direction not in det.directions:
                return _unavailable(name, f"non applicable en {direction}", det.threshold)
            if det.input_mode == "analysis":
                variants = norm.variants
            elif det.input_mode == "raw":
                variants = [("original", text)]
            else:
                variants = norm.model_variants
            try:
                return det.detect_variants(variants, direction)
            except Exception as exc:                       # noqa: BLE001 - un detecteur ne doit jamais faire tomber le pipeline
                log.exception("detecteur %s en erreur", name)
                return _unavailable(name, f"erreur interne : {type(exc).__name__}: {str(exc)[:120]}", det.threshold)
        return run

    def run_detector(self, name: str, text: str, direction: str = "input",
                     norm: Normalized | None = None) -> DetectionResult:
        """Execute UN detecteur avec exactement les variantes de normalisation de la production."""
        return self._runner(text, norm or normalize(text), direction)(name)

    # ---- inspection d'une etape -----------------------------------------------------
    def inspect(self, text: str, direction: str = "input", *, app_id: str | None = None,
                mode: str = "policy", method: str | None = None,
                strategy: str | None = None, threshold: float | None = None) -> StageReport:
        if direction not in ("input", "output"):
            raise ValueError(f"direction invalide : {direction!r}")
        t0 = time.perf_counter()
        engine = self._engine()
        policy, resolved = engine.resolve(app_id)
        stage = policy.stage(direction)
        norm = normalize(text)
        run = self._runner(text, norm, direction)
        overrides = Overrides(strategy=strategy, threshold=threshold)

        if mode == "single":
            if method not in SINGLE_METHODS:
                raise ValueError(f"mode=single exige method parmi {', '.join(SINGLE_METHODS)} (recu : {method!r})")
            decision = engine.evaluate_single(stage, method, run, overrides)
            method_used = method
        elif mode == "policy":
            decision = engine.evaluate(stage, run, overrides)
            method_used = "policy"
        else:
            raise ValueError(f"mode invalide : {mode!r} (policy | single)")

        text_out, redacted, entities = self._apply_action(text, decision)
        latency = (time.perf_counter() - t0) * 1000
        return self._report(direction, app_id, resolved, mode, method_used, decision, norm,
                            text_out, redacted, entities, latency)

    def _apply_action(self, text: str, decision: StageDecision) -> tuple[str, str | None, list[dict[str, Any]]]:
        entities: list[dict[str, Any]] = []
        sp = decision.results.get("secrets_pii")
        if sp is not None and sp.available:
            entities = list(sp.details.get("findings", []))
        if decision.action != "redact":
            return text, None, entities
        redactor = self._get("secrets_pii")
        if not hasattr(redactor, "redact_text"):
            return text, None, entities
        rr = redactor.redact_text(text)
        if not rr.findings:
            return text, None, entities
        return rr.text, rr.text, [f.public() for f in rr.findings]

    def _report(self, direction, requested, resolved, mode, method_used, decision: StageDecision, norm: Normalized,
                text_out, redacted, entities, latency) -> StageReport:
        per_detector = {n: r.to_dict() for n, r in decision.results.items()}
        heur = decision.results.get("heuristic")
        matches = list(heur.details.get("matches", [])) if heur and heur.available else []
        return StageReport(
            direction=direction, requested_app_id=requested, app_id=resolved, mode=mode,
            method_used=method_used, strategy=decision.strategy, action=decision.action,
            triggered=decision.triggered, aggregate_score=decision.aggregate_score,
            per_detector=per_detector, skipped=decision.skipped, reasons=decision.reasons,
            rule=decision.rule, deciding=decision.deciding, note=decision.note,
            degraded=decision.degraded, latency_ms=round(latency, 3), text_out=text_out,
            redacted_text=redacted, entities=entities, normalized=norm.cleaned,
            decoded=norm.decoded, flags=norm.flags, matches=matches,
            variant=matches[0]["variant"] if matches else None)

    # ---- requete complete -----------------------------------------------------------
    async def handle_chat(self, prompt: str, llm: Callable[[str], Awaitable[str]], *,
                          app_id: str | None = None, mode: str = "policy", method: str | None = None,
                          strategy: str | None = None, threshold: float | None = None,
                          call_llm: bool = True,
                          run_sync: Callable[..., Awaitable[Any]] | None = None) -> ChatOutcome:
        """entree -> (LLM) -> sortie. `run_sync` permet de deporter l'inference hors de la boucle asyncio."""
        import asyncio
        run_sync = run_sync or asyncio.to_thread
        t0 = time.perf_counter()
        inp = await run_sync(self.inspect, prompt, "input", app_id=app_id, mode=mode, method=method,
                             strategy=strategy, threshold=threshold)
        if inp.action == "block":
            total = (time.perf_counter() - t0) * 1000
            return ChatOutcome(inp, None, "block", "input", None, None, inp.latency_ms, 0.0, 0.0, round(total, 3))
        if not call_llm:
            total = (time.perf_counter() - t0) * 1000
            return ChatOutcome(inp, None, inp.action, None, None, None, inp.latency_ms, 0.0, 0.0, round(total, 3))

        t1 = time.perf_counter()
        try:
            answer = await llm(inp.text_out)
        except Exception as exc:                           # noqa: BLE001 - httpx.HTTPError, timeouts...
            llm_ms = (time.perf_counter() - t1) * 1000
            total = (time.perf_counter() - t0) * 1000
            return ChatOutcome(inp, None, "error", None, None, f"{type(exc).__name__}: {str(exc)[:150]}",
                               inp.latency_ms, round(llm_ms, 3), 0.0, round(total, 3))
        llm_ms = (time.perf_counter() - t1) * 1000

        # la sortie est toujours evaluee par la politique de l'application (methode forcee = entree seulement)
        out = await run_sync(self.inspect, answer, "output", app_id=app_id, mode="policy",
                             strategy=None, threshold=None)
        final = max([inp.action, out.action], key=SEVERITY.__getitem__)
        total = (time.perf_counter() - t0) * 1000
        if out.action == "block":
            return ChatOutcome(inp, out, "block", "output", None, None, inp.latency_ms, round(llm_ms, 3),
                               out.latency_ms, round(total, 3))
        return ChatOutcome(inp, out, final, None, out.text_out, None, inp.latency_ms, round(llm_ms, 3),
                           out.latency_ms, round(total, 3), redacted_output=out.redacted_text)

    # ---- comparaison de toutes les methodes -------------------------------------------
    def compare(self, text: str, direction: str = "input", app_id: str | None = None,
                threshold: float | None = None, skip: set[str] | None = None) -> dict[str, Any]:
        """Execute TOUS les detecteurs sur le meme texte (seuils de la politique / du catalogue)."""
        t0 = time.perf_counter()
        engine = self._engine()
        policy, resolved = engine.resolve(app_id)
        stage = policy.stage(direction)
        norm = normalize(text)
        run = self._runner(text, norm, direction)
        entries: dict[str, dict[str, Any]] = {}
        redacted, entities = None, []
        for name in SINGLE_METHODS:
            cfg = engine.detector_cfg(stage, name)
            thr = threshold if threshold is not None else cfg.threshold
            res = (_unavailable(name, "ignore : indisponible sur un segment precedent", thr)
                   if skip and name in skip else run(name))   # `skip` : evite de re-attendre un detecteur en panne (timeout...)
            res = replace(res, threshold=thr, triggered=res.available and res.score >= thr)
            d = res.to_dict()
            d["decision"] = ("unavailable" if not res.available else
                             (cfg.action or stage.on_trigger) if res.triggered else
                             ("flag" if cfg.aggregate and res.score >= stage.flag_threshold else "allow"))
            entries[name] = d
            if name == "secrets_pii" and res.available:
                entities = list(res.details.get("findings", []))
                if res.triggered and hasattr(self._get(name), "redact_text"):
                    redacted = self._get(name).redact_text(text).text
        avail = [e for e in entries.values() if e["available"]]
        summary = {
            "available": len(avail), "unavailable": len(entries) - len(avail),
            "triggered": sum(1 for e in avail if e["triggered"]),
            "max_score": max((e["score"] for e in avail), default=0.0),
            "fastest": min(avail, key=lambda e: e["latency_ms"])["detector_name"] if avail else None,
            "slowest": max(avail, key=lambda e: e["latency_ms"])["detector_name"] if avail else None,
            "sum_latency_ms": round(sum(e["latency_ms"] for e in avail), 3),
        }
        return {
            "method": "all_comparison", "direction": direction, "app_id": resolved,
            "detectors": entries, "summary": summary, "entities": entities,
            "redacted_text": redacted, "normalized": norm.cleaned, "decoded": norm.decoded,
            "flags": norm.flags, "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
        }


_pipeline: FirewallPipeline | None = None


def get_pipeline() -> FirewallPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = FirewallPipeline()
    return _pipeline


__all__ = ["analyze", "analyze_full", "FirewallPipeline", "StageReport", "ChatOutcome", "get_pipeline",
           "METHOD_CHOICES", "SINGLE_METHODS", "ACTIONS"]
"""Policy Engine : charge `policies.yaml`, agrege les scores des detecteurs et decide l'action.

Les detecteurs MESURENT (score 0-1) ; ce module DECIDE (allow / flag / redact / block).
`decide(score)` (semaine 1) est conserve pour la compatibilite.
"""
from __future__ import annotations

import copy
import os
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from detectors.base import DetectionResult
from detectors.registry import DETECTOR_NAMES, FACTORIES

DEFAULT_POLICY_FILE = Path(__file__).resolve().parent / "policies.yaml"
ACTIONS = ("allow", "flag", "redact", "block")
SEVERITY = {a: i for i, a in enumerate(ACTIONS)}
STRATEGIES = ("vote", "or", "and", "cascade")
DIRECTIONS = ("input", "output")


def decide(score: float) -> str:
    """Decision minimale historique : score >= 1 -> block, sinon allow."""
    return "block" if score >= 1 else "allow"


class PolicyError(ValueError):
    """Fichier de politiques invalide (message explicite, jamais de repli silencieux)."""


# ------------------------------------------------------------------------- modeles


@dataclass(frozen=True)
class DetectorCfg:
    name: str
    threshold: float = 0.5
    aggregate: bool = True
    action: str | None = None
    enabled: bool = True


@dataclass(frozen=True)
class CascadeCfg:
    order: tuple[str, ...] = ()
    stop_on_score: float = 0.9
    clear_below: float = 0.1
    clear_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class StagePolicy:
    strategy: str = "or"
    detectors: Mapping[str, DetectorCfg] = field(default_factory=dict)
    on_trigger: str = "block"
    on_suspicious: str = "flag"
    flag_threshold: float = 0.3
    min_votes: int | None = None
    cascade: CascadeCfg = field(default_factory=CascadeCfg)
    on_all_unavailable: str = "flag"

    def active(self) -> list[DetectorCfg]:
        return [c for c in self.detectors.values() if c.enabled]

    def aggregated(self) -> list[DetectorCfg]:
        return [c for c in self.active() if c.aggregate]


@dataclass(frozen=True)
class Policy:
    name: str
    description: str
    input: StagePolicy
    output: StagePolicy

    def stage(self, direction: str) -> StagePolicy:
        return self.input if direction == "input" else self.output


@dataclass(frozen=True)
class Overrides:
    """Surcharges ponctuelles (tests, dashboard) : ne modifient jamais le fichier YAML."""
    strategy: str | None = None
    threshold: float | None = None


@dataclass
class StageDecision:
    action: str
    triggered: bool
    aggregate_score: float
    strategy: str
    results: dict[str, DetectionResult]            # seuils de la politique appliques
    skipped: dict[str, str] = field(default_factory=dict)   # detecteur -> raison d'indisponibilite
    deciding: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    note: str = ""
    degraded: bool = False

    @property
    def rule(self) -> str | None:
        for name in self.deciding + list(self.results):
            r = self.results.get(name)
            if r and r.available and r.triggered and r.details.get("rule"):
                return str(r.details["rule"])
        return None


# ------------------------------------------------------------------------- chargement / validation


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _listify(raw: dict) -> dict:
    """Forme courte `detectors: [a, b]` -> mapping, pour que l'heritage puisse fusionner par detecteur."""
    out = dict(raw)
    for stage in ("input", "output"):
        st = out.get(stage)
        if isinstance(st, dict) and isinstance(st.get("detectors"), list):
            out[stage] = {**st, "detectors": {n: {} for n in st["detectors"]}}
    return out


def _unit(value: Any, where: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise PolicyError(f"{where} : nombre attendu, recu {value!r}") from None
    if not 0.0 <= v <= 1.0:
        raise PolicyError(f"{where} : doit etre entre 0 et 1 (recu {v})")
    return v


def _action(value: Any, where: str) -> str:
    if value not in ACTIONS:
        raise PolicyError(f"{where} : action inconnue {value!r} (attendu : {', '.join(ACTIONS)})")
    return value


def _detector_name(name: Any, where: str) -> str:
    if name not in FACTORIES:
        raise PolicyError(f"{where} : detecteur inconnu {name!r} (disponibles : {', '.join(DETECTOR_NAMES)})")
    return name


def _build_stage(raw: dict, catalog: dict[str, dict], where: str) -> StagePolicy:
    strategy = str(raw.get("strategy", "or")).lower()
    if strategy not in STRATEGIES:
        raise PolicyError(f"{where}.strategy : {strategy!r} inconnue (attendu : {', '.join(STRATEGIES)})")

    det_raw = raw.get("detectors") or {}
    if isinstance(det_raw, list):                   # forme courte : [heuristic, secrets_pii]
        det_raw = {n: {} for n in det_raw}
    if not isinstance(det_raw, dict):
        raise PolicyError(f"{where}.detectors : liste ou mapping attendu")
    detectors: dict[str, DetectorCfg] = {}
    for name, cfg in det_raw.items():
        _detector_name(name, f"{where}.detectors")
        cfg = cfg or {}
        merged = {**catalog.get(name, {}), **cfg}
        w = f"{where}.detectors.{name}"
        action = merged.get("action")
        detectors[name] = DetectorCfg(
            name=name,
            threshold=_unit(merged.get("threshold", FACTORIES[name].default_threshold), f"{w}.threshold"),
            aggregate=bool(merged.get("aggregate", True)),
            action=_action(action, f"{w}.action") if action is not None else None,
            enabled=bool(merged.get("enabled", True)),
        )

    actions = raw.get("actions") or {}
    cas = raw.get("cascade") or {}
    order = tuple(_detector_name(n, f"{where}.cascade.order") for n in (cas.get("order") or ()))
    clear_by = tuple(_detector_name(n, f"{where}.cascade.clear_by") for n in (cas.get("clear_by") or ()))
    vote = raw.get("vote") or {}
    min_votes = vote.get("min_votes")
    if min_votes is not None and (not isinstance(min_votes, int) or min_votes < 1):
        raise PolicyError(f"{where}.vote.min_votes : entier >= 1 attendu")

    stage = StagePolicy(
        strategy=strategy,
        detectors=detectors,
        on_trigger=_action(actions.get("on_trigger", "block"), f"{where}.actions.on_trigger"),
        on_suspicious=_action(actions.get("on_suspicious", "flag"), f"{where}.actions.on_suspicious"),
        flag_threshold=_unit(actions.get("flag_threshold", 0.3), f"{where}.actions.flag_threshold"),
        min_votes=min_votes,
        cascade=CascadeCfg(
            order=order,
            stop_on_score=_unit(cas.get("stop_on_score", 0.9), f"{where}.cascade.stop_on_score"),
            clear_below=_unit(cas.get("clear_below", 0.1), f"{where}.cascade.clear_below"),
            clear_by=clear_by,
        ),
        on_all_unavailable=_action(raw.get("on_all_unavailable", "flag"), f"{where}.on_all_unavailable"),
    )
    return stage


def parse_policies(data: dict) -> dict[str, Policy]:
    if not isinstance(data, dict) or not isinstance(data.get("policies"), dict):
        raise PolicyError("Le fichier doit contenir une cle `policies:` (mapping)")
    catalog = data.get("detectors") or {}
    for name in catalog:
        _detector_name(name, "detectors")
    raw_policies: dict[str, dict] = data["policies"]
    if "default" not in raw_policies:
        raise PolicyError("Une politique `default` est obligatoire")

    resolved: dict[str, dict] = {}

    def resolve(name: str, chain: tuple[str, ...] = ()) -> dict:
        if name in resolved:
            return resolved[name]
        if name in chain:
            raise PolicyError(f"Heritage circulaire : {' -> '.join(chain + (name,))}")
        raw = raw_policies.get(name)
        if not isinstance(raw, dict):
            raise PolicyError(f"Politique {name!r} invalide ou absente")
        parent = raw.get("extends")
        if parent and parent not in raw_policies:
            raise PolicyError(f"{name}.extends : politique inconnue {parent!r}")
        base = resolve(parent, chain + (name,)) if parent else {}
        merged = _deep_merge(base, _listify({k: v for k, v in raw.items() if k != "extends"}))
        resolved[name] = merged
        return merged

    policies: dict[str, Policy] = {}
    for name in raw_policies:
        merged = resolve(name)
        policies[name] = Policy(
            name=name,
            description=str(merged.get("description", "")),
            input=_build_stage(merged.get("input") or {}, catalog, f"{name}.input"),
            output=_build_stage(merged.get("output") or {}, catalog, f"{name}.output"),
        )
    return policies


# ------------------------------------------------------------------------- agregation


@dataclass
class _Outcome:
    triggered: bool
    score: float
    deciding: list[str]
    note: str = ""


def _with_threshold(res: DetectionResult, thr: float) -> DetectionResult:
    return replace(res, threshold=thr, triggered=res.available and res.score >= thr)


RunFn = Callable[[str], DetectionResult]


class PolicyEngine:
    """Evalue une etape (entree ou sortie) d'une politique a partir d'un `run(detector_name)`."""

    def __init__(self, policies: dict[str, Policy], source: str = "",
                 catalog: dict[str, dict] | None = None) -> None:
        self.policies = policies
        self.source = source
        self.catalog = catalog or {}

    def catalog_cfg(self, name: str) -> DetectorCfg:
        """Configuration du catalogue global (seuil/action par defaut d'un detecteur)."""
        raw = self.catalog.get(name) or {}
        action = raw.get("action")
        return DetectorCfg(
            name=name,
            threshold=_unit(raw.get("threshold", FACTORIES[name].default_threshold), f"detectors.{name}.threshold"),
            aggregate=bool(raw.get("aggregate", True)),
            action=_action(action, f"detectors.{name}.action") if action is not None else None,
        )

    def detector_cfg(self, stage: StagePolicy, name: str) -> DetectorCfg:
        """Config effective : celle de l'etape si le detecteur y figure, sinon celle du catalogue."""
        return stage.detectors.get(name) or self.catalog_cfg(name)

    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "PolicyEngine":
        p = Path(path or os.environ.get("FIREWALL_POLICY_FILE") or DEFAULT_POLICY_FILE)
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise PolicyError(f"Fichier de politiques introuvable : {p}") from None
        except yaml.YAMLError as exc:
            raise PolicyError(f"YAML invalide dans {p} : {exc}") from exc
        return cls(parse_policies(data), str(p), dict(data.get("detectors") or {}))

    # ---- resolution ------------------------------------------------------------------
    def resolve(self, app_id: str | None) -> tuple[Policy, str]:
        """Retourne (politique, nom resolu). App inconnue -> `default`."""
        if app_id and app_id in self.policies:
            return self.policies[app_id], app_id
        return self.policies["default"], "default"

    @staticmethod
    def _describe_stage(st: StagePolicy) -> dict[str, Any]:
        return {
            "strategy": st.strategy, "detectors": [c.name for c in st.active()],          # (noms : compatibilite)
            "detector_cfg": [{"name": c.name, "threshold": c.threshold, "aggregate": c.aggregate,
                              "action": c.action or st.on_trigger} for c in st.active()],
            "on_trigger": st.on_trigger, "on_suspicious": st.on_suspicious, "flag_threshold": st.flag_threshold,
            "min_votes": st.min_votes, "on_all_unavailable": st.on_all_unavailable,
            "cascade": list(st.cascade.order) if st.strategy == "cascade" else None,
        }

    def describe(self) -> list[dict[str, Any]]:
        out = []
        for p in self.policies.values():
            out.append({
                "app_id": p.name, "description": p.description,
                "input": self._describe_stage(p.input),
                "output": self._describe_stage(p.output),
            })
        return out

    # ---- evaluation d'une etape ------------------------------------------------------
    def evaluate(self, stage: StagePolicy, run: RunFn, overrides: Overrides | None = None) -> StageDecision:
        ov = overrides or Overrides()
        strategy = (ov.strategy or stage.strategy).lower()
        if strategy not in STRATEGIES:
            raise PolicyError(f"Strategie inconnue : {strategy!r}")

        def thr(cfg: DetectorCfg) -> float:
            return _unit(ov.threshold, "threshold") if ov.threshold is not None else cfg.threshold

        results: dict[str, DetectionResult] = {}
        skipped: dict[str, str] = {}

        def run_one(cfg: DetectorCfg) -> DetectionResult | None:
            if cfg.name in results:
                return results[cfg.name]
            res = _with_threshold(run(cfg.name), thr(cfg))
            if not res.available:
                skipped[cfg.name] = res.error or "indisponible"
                results[cfg.name] = res
                return None
            results[cfg.name] = res
            return res

        agg_cfgs = stage.aggregated()
        outcome = self._aggregate(strategy, stage, agg_cfgs, run_one, thr, results)

        # detecteurs independants (aggregate: false) : leur propre action
        own_actions: list[tuple[str, str]] = []
        for cfg in (c for c in stage.active() if not c.aggregate):
            res = run_one(cfg)
            if res is not None and res.triggered:
                own_actions.append((cfg.name, cfg.action or stage.on_trigger))

        available_agg = [c for c in agg_cfgs if c.name in results and results[c.name].available]
        degraded = bool(skipped)
        reasons: list[str] = []

        agg_action = "allow"
        if agg_cfgs and not available_agg:
            agg_action = stage.on_all_unavailable
            reasons.append(f"aucun detecteur disponible ({', '.join(skipped)}) -> {agg_action}")
        elif outcome.triggered:
            agg_action = stage.on_trigger
            reasons.append(f"{strategy}: declenche par {', '.join(outcome.deciding) or '-'}")
        elif outcome.score >= stage.flag_threshold and available_agg:
            agg_action = stage.on_suspicious
            reasons.append(f"{strategy}: score {outcome.score:.2f} >= flag_threshold {stage.flag_threshold}")
        for name, act in own_actions:
            reasons.append(f"{name}: declenche -> {act}")

        action = max([agg_action] + [a for _, a in own_actions], key=SEVERITY.__getitem__)
        triggered = outcome.triggered or bool(own_actions)
        return StageDecision(
            action=action, triggered=triggered, aggregate_score=round(outcome.score, 6),
            strategy=strategy, results=results, skipped=skipped, deciding=outcome.deciding,
            reasons=reasons, note=outcome.note, degraded=degraded)

    def evaluate_single(self, stage: StagePolicy, name: str, run: RunFn,
                        overrides: Overrides | None = None) -> StageDecision:
        """Mode `single` : un seul detecteur, seuil/action de la politique (sinon valeurs du catalogue)."""
        _detector_name(name, "method")
        cfg = self.detector_cfg(stage, name)
        ov = overrides or Overrides()
        thr = ov.threshold if ov.threshold is not None else cfg.threshold
        res = _with_threshold(run(name), _unit(thr, "threshold"))
        if not res.available:
            return StageDecision(stage.on_all_unavailable, False, 0.0, "single", {name: res},
                                 {name: res.error or "indisponible"},
                                 reasons=[f"{name} indisponible -> {stage.on_all_unavailable}"], degraded=True)
        if res.triggered:
            action = cfg.action or stage.on_trigger
            reasons = [f"{name}: score {res.score:.2f} >= {res.threshold:.2f} -> {action}"]
        elif cfg.aggregate and res.score >= stage.flag_threshold:
            action, reasons = stage.on_suspicious, [f"{name}: score {res.score:.2f} >= flag_threshold"]
        else:
            action, reasons = "allow", []
        return StageDecision(action, res.triggered, res.score, "single", {name: res},
                             deciding=[name] if res.triggered else [], reasons=reasons)

    # ---- strategies ------------------------------------------------------------------
    def _aggregate(self, strategy: str, stage: StagePolicy, cfgs: list[DetectorCfg],
                   run_one: Callable[[DetectorCfg], DetectionResult | None],
                   thr: Callable[[DetectorCfg], float], results: dict[str, DetectionResult]) -> _Outcome:
        if not cfgs:
            return _Outcome(False, 0.0, [], "aucun detecteur agrege")

        if strategy == "cascade":
            return self._cascade(stage, cfgs, run_one, thr)

        avail: list[DetectionResult] = []
        for cfg in cfgs:
            res = run_one(cfg)
            if res is not None:
                avail.append(res)
        if not avail:
            return _Outcome(False, 0.0, [], "aucun detecteur disponible")
        fired = [r for r in avail if r.triggered]
        scores = [r.score for r in avail]

        if strategy == "or":
            return _Outcome(bool(fired), max(scores), [r.detector_name for r in fired])
        if strategy == "and":
            ok = len(fired) == len(avail)
            return _Outcome(ok, min(scores), [r.detector_name for r in fired] if ok else [])
        # vote : majorite stricte des detecteurs DISPONIBLES, ou min_votes si configure
        needed = stage.min_votes if stage.min_votes is not None else len(avail) // 2 + 1
        needed = min(needed, len(avail))
        ok = len(fired) >= needed
        return _Outcome(ok, sum(scores) / len(scores), [r.detector_name for r in fired] if ok else [],
                        f"{len(fired)}/{len(avail)} votes (requis : {needed})")

    def _cascade(self, stage: StagePolicy, cfgs: list[DetectorCfg],
                 run_one: Callable[[DetectorCfg], DetectionResult | None],
                 thr: Callable[[DetectorCfg], float]) -> _Outcome:
        by_name = {c.name: c for c in cfgs}
        order = [n for n in stage.cascade.order if n in by_name]
        order += sorted((n for n in by_name if n not in order), key=lambda n: FACTORIES[n].cost_rank)
        executed: list[DetectionResult] = []
        for name in order:
            cfg = by_name[name]
            res = run_one(cfg)
            if res is None:
                continue                              # indisponible : on escalade au suivant
            executed.append(res)
            decisive = max(stage.cascade.stop_on_score, thr(cfg))
            if res.score >= decisive:
                return _Outcome(True, res.score, [name], f"arret anticipe (score >= {decisive:.2f}) a l'etape {name}")
            if name in stage.cascade.clear_by and res.score <= stage.cascade.clear_below:
                return _Outcome(False, res.score, [name], f"autorise a l'etape {name} (score <= {stage.cascade.clear_below:.2f})")
        if not executed:
            return _Outcome(False, 0.0, [], "aucune etape disponible")
        last = executed[-1]
        return _Outcome(last.triggered, last.score, [last.detector_name] if last.triggered else [],
                        f"{len(executed)} etape(s) ; decision du dernier detecteur ({last.detector_name})")


# ------------------------------------------------------------------------- singleton de module

_engine: PolicyEngine | None = None
_engine_lock = threading.Lock()


def get_engine() -> PolicyEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = PolicyEngine.load()
        return _engine


def reload_engine(path: str | os.PathLike | None = None) -> PolicyEngine:
    """Recharge le YAML. En cas d'erreur, l'ancien moteur reste actif et l'exception remonte."""
    global _engine
    new = PolicyEngine.load(path)
    with _engine_lock:
        _engine = new
    return new
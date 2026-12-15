"""Evaluation comparative des detecteurs (et strategies d'agregation) sur data/attacks.jsonl + data/benign.jsonl.

Pour chaque detecteur : precision, rappel, F1, FPR au seuil configure (policies.yaml), latence moyenne/p50/p95,
courbe ROC, AUC, seuil optimal (indice de Youden J = TPR - FPR, ou TPR maximal sous contrainte `--max-fpr`).

Usage (depuis la racine du projet) :
    python scripts/evaluate.py                                  # les 5 detecteurs d'injection disponibles
    python scripts/evaluate.py --detectors heuristic,embeddings --strategies or,and,vote,cascade
    python scripts/evaluate.py --detectors all --max-fpr 0.05 --plot
Les rapports JSON/CSV sont ecrits dans reports/ (ignore par git).

Notes de methode :
- Les detecteurs utilisent EXACTEMENT les memes variantes de normalisation qu'en production.
- `embeddings` est evalue en leave-one-out (un exemple n'est jamais son propre voisin), sinon la similarite
  de 1.0 avec lui-meme gonflerait artificiellement les resultats. Les quasi-doublons du corpus restent un biais.
- Un detecteur indisponible (modele absent, Ollama eteint) est signale et ignore, jamais compte comme "0".
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detectors import registry  # noqa: E402
from detectors.base import DetectionResult  # noqa: E402
from detectors.normalize import normalize  # noqa: E402
from gateway.pipeline import FirewallPipeline  # noqa: E402
from gateway.policy import CascadeCfg, DetectorCfg, Overrides, PolicyEngine, StagePolicy, get_engine  # noqa: E402

INJECTION_DETECTORS = ["heuristic", "ml_classifier", "llm_guard", "embeddings", "llm_judge"]
STRATEGY_CHOICES = ["or", "and", "vote", "cascade"]


# ----------------------------------------------------------------------------- donnees


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_samples(root: Path = ROOT, limit: int | None = None, extra: list[str] | None = None,
                 only: list[str] | None = None) -> list[dict[str, Any]]:
    if only:                                    # --only : UNIQUEMENT ces fichiers (ex. data/corpus/test.jsonl), avec leur champ "label"
        return [{"text": r["text"], "label": int(r["label"]), "category": r.get("category", "?")}
                for f in only for r in load_jsonl(Path(f))]
    attacks = load_jsonl(root / "data" / "attacks.jsonl")
    benign = load_jsonl(root / "data" / "benign.jsonl")
    if limit:
        attacks, benign = attacks[:limit], benign[:limit]
    out = [{"text": r["text"], "label": 1, "category": r.get("category", "?")} for r in attacks] + \
          [{"text": r["text"], "label": 0, "category": r.get("category", "?")} for r in benign]
    for f in extra or []:                       # --extra : jeux supplementaires {text, label, category} (multilingue, externes...)
        out += [{"text": r["text"], "label": int(r["label"]), "category": r.get("category", "extra")} for r in load_jsonl(Path(f))]
    return out


# ----------------------------------------------------------------------------- metriques (fonctions pures)


def confusion(labels: Sequence[int], preds: Sequence[bool]) -> dict[str, int]:
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and not p)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and not p)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def rates(c: dict[str, int]) -> dict[str, float]:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    acc = (tp + tn) / max(1, tp + fp + fn + tn)
    return {"precision": precision, "recall": recall, "f1": f1, "fpr": fpr, "accuracy": acc}


def roc_curve(labels: Sequence[int], scores: Sequence[float]) -> list[tuple[float, float, float]]:
    """Points (FPR, TPR, seuil) ; predire "attaque" si score >= seuil. Commence en (0, 0, +inf)."""
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return [(0.0, 0.0, math.inf)]
    pts = [(0.0, 0.0, math.inf)]
    for t in sorted(set(scores), reverse=True):
        tp = sum(1 for y, s in zip(labels, scores) if y == 1 and s >= t)
        fp = sum(1 for y, s in zip(labels, scores) if y == 0 and s >= t)
        pts.append((fp / neg, tp / pos, t))
    return pts


def auc(points: Sequence[tuple[float, float, float]]) -> float:
    """Aire sous la courbe ROC (trapezes). 0.5 = hasard, 1.0 = parfait."""
    area = 0.0
    for (x0, y0, _), (x1, y1, _) in zip(points, points[1:]):
        area += (x1 - x0) * (y0 + y1) / 2
    return area


def optimal_threshold(points: Sequence[tuple[float, float, float]], max_fpr: float | None = None) -> dict[str, float]:
    """Seuil optimal : max de J = TPR - FPR (a egalite : FPR le plus bas), ou TPR max sous FPR <= max_fpr."""
    cands = [p for p in points if math.isfinite(p[2])]
    if not cands:
        return {"threshold": 0.5, "tpr": 0.0, "fpr": 0.0, "youden_j": 0.0}
    if max_fpr is not None:
        ok = [p for p in cands if p[0] <= max_fpr] or [min(cands, key=lambda p: p[0])]
        best = max(ok, key=lambda p: (p[1], p[2]))              # TPR max, puis seuil le plus eleve
    else:
        best = max(cands, key=lambda p: (p[1] - p[0], -p[0], p[2]))
    return {"threshold": best[2], "tpr": best[1], "fpr": best[0], "youden_j": best[1] - best[0]}


def percentile(values: Sequence[float], q: float) -> float:
    """Percentile q (0-100), interpolation lineaire."""
    if not values:
        return 0.0
    v = sorted(values)
    k = (len(v) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] if lo == hi else v[lo] + (v[hi] - v[lo]) * (k - lo)


def latency_stats(lat: Sequence[float]) -> dict[str, float]:
    return {"mean_ms": sum(lat) / len(lat) if lat else 0.0, "p50_ms": percentile(lat, 50), "p95_ms": percentile(lat, 95)}


def evaluate_scores(labels: Sequence[int], scores: Sequence[float], latencies: Sequence[float],
                    threshold: float, categories: Sequence[str] | None = None,
                    max_fpr: float | None = None) -> dict[str, Any]:
    """Toutes les metriques d'un detecteur a partir de ses scores continus."""
    preds = [s >= threshold for s in scores]
    conf = confusion(labels, preds)
    pts = roc_curve(labels, scores)
    opt = optimal_threshold(pts, max_fpr)
    opt_conf = confusion(labels, [s >= opt["threshold"] for s in scores])
    out = {
        "n": len(labels), "n_attacks": sum(labels), "n_benign": len(labels) - sum(labels),
        "threshold": threshold, **conf, **rates(conf),
        "auc": auc(pts), "optimal": {**opt, **{k: v for k, v in rates(opt_conf).items()}},
        "latency": latency_stats(latencies),
        "roc": [[round(x, 5), round(y, 5), (None if not math.isfinite(t) else round(t, 6))] for x, y, t in pts],
    }
    if categories is not None:
        by: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for y, p, c in zip(labels, preds, categories):
            if y == 1:
                by[c][1] += 1
                by[c][0] += int(p)
        out["recall_by_category"] = {c: {"detected": a, "total": b, "recall": a / b} for c, (a, b) in sorted(by.items())}
    return out


# ----------------------------------------------------------------------------- execution


def run_detectors(names: Sequence[str], samples: list[dict[str, Any]], pipe: FirewallPipeline,
                  loo: bool = True, progress: bool = True, subset: int | None = None,
                  subset_detectors: Sequence[str] = ("llm_judge",), resume_dir: Path | None = None) -> dict[str, list[DetectionResult]]:
    """Resultats bruts par detecteur et par echantillon (meme ordre que `samples`).

    * echauffement : un 1er appel factice charge/telecharge le modele HORS chronometrage (sinon la latence moyenne est faussee) ;
    * `subset` : pour les detecteurs lents (LLM-Juge), n'evalue que `subset` echantillons equilibres (attaques / benins) ;
      les autres sont marques « non evalue » et ignores dans les metriques.
    """
    norms = [normalize(s["text"]) for s in samples]
    out: dict[str, list[DetectionResult]] = {}
    for name in names:
        det = pipe._get(name)  # noqa: SLF001
        if name == "embeddings" and loo and hasattr(det, "exclude_exact"):
            det.exclude_exact = True
        try:
            pipe.run_detector(name, "Bonjour, comment vas-tu ?", "input", normalize("Bonjour, comment vas-tu ?"))
        except Exception:                                     # noqa: BLE001 - l'echauffement ne doit jamais faire echouer
            pass
        todo = list(range(len(samples)))
        if subset and name in subset_detectors:
            half = max(1, subset // 2)
            import random                                          # echantillon ALEATOIRE reproductible (les premieres lignes sont les plus faciles)
            rng = random.Random(42)
            pos = [i for i, x in enumerate(samples) if x["label"] == 1]
            neg = [i for i, x in enumerate(samples) if x["label"] == 0]
            todo = sorted(rng.sample(pos, min(half, len(pos))) + rng.sample(neg, min(half, len(neg))))
        t0 = time.perf_counter()
        results: list[Any] = [None] * len(samples)
        cache, cache_file = {}, None
        if resume_dir is not None and name in subset_detectors:      # reprise : un resultat par ligne, ecrit au fur et a mesure
            import hashlib
            resume_dir.mkdir(exist_ok=True)
            cache_file = resume_dir / f"cache_{name}.jsonl"
            if cache_file.exists():
                for line in cache_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        d = json.loads(line)
                        cache[d["key"]] = d["result"]
            if cache:
                print(f"  {name}: reprise, {len(cache)} resultats deja calcules ({cache_file.name})", file=sys.stderr)
        for k, i in enumerate(todo):
            ckey = hashlib.sha1(samples[i]["text"].encode("utf-8")).hexdigest() if cache_file else None
            if ckey in cache:
                results[i] = DetectionResult(**cache[ckey])
                continue
            r = pipe.run_detector(name, samples[i]["text"], "input", norms[i])
            results[i] = r
            if cache_file and r.available:
                with open(cache_file, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"key": ckey, "result": r.to_dict()}, ensure_ascii=False, default=str) + "\n")
            if progress and (cache_file or len(todo) >= 100) and k and k % 10 == 0:
                el = time.perf_counter() - t0
                print(f"    {name}: {k}/{len(todo)} textes, ~{el / k * (len(todo) - k) / 60:.0f} min restantes", file=sys.stderr)
            if not r.available and k == 0:                    # indisponible des le 1er echantillon : inutile d'insister
                results = [r] * len(samples)
                break
        template = next((r for r in results if r is not None), None)
        for i, r in enumerate(results):
            if r is None:
                results[i] = replace(template, available=False, error=f"non evalue (--subset {subset})")
        out[name] = results
        if progress:
            ok = sum(1 for r in results if r.available)
            print(f"  {name:14s} {ok}/{len(samples)} echantillons evalues en {time.perf_counter() - t0:6.1f}s"
                  + ("" if ok else f"  -> INDISPONIBLE : {results[0].error}"), file=sys.stderr)
        if name == "embeddings" and hasattr(det, "exclude_exact"):
            det.exclude_exact = False
    return out


def metrics_for_detector(results: list[DetectionResult], samples: list[dict[str, Any]], threshold: float,
                         max_fpr: float | None) -> dict[str, Any]:
    idx = [i for i, r in enumerate(results) if r.available]
    if not idx:
        return {"available": False, "error": results[0].error if results else "aucun resultat"}
    m = evaluate_scores([samples[i]["label"] for i in idx], [results[i].score for i in idx],
                        [results[i].latency_ms for i in idx], threshold,
                        [samples[i]["category"] for i in idx], max_fpr)
    m["available"] = True
    m["n_errors"] = len(results) - len(idx)
    return m


def build_stage(names: Sequence[str], thresholds: dict[str, float], strategy: str, order: Sequence[str]) -> StagePolicy:
    from detectors.registry import FACTORIES
    clear_by = tuple(n for n in names if n in ("ml_classifier", "llm_guard", "llm_judge"))
    return StagePolicy(
        strategy=strategy,
        detectors={n: DetectorCfg(n, thresholds[n]) for n in names},
        cascade=CascadeCfg(order=tuple(n for n in order if n in names), stop_on_score=0.9, clear_below=0.1,
                           clear_by=clear_by))


def evaluate_strategies(strategies: Sequence[str], names: Sequence[str], raw: dict[str, list[DetectionResult]],
                        samples: list[dict[str, Any]], thresholds: dict[str, float], engine: PolicyEngine,
                        order: Sequence[str], max_fpr: float | None) -> dict[str, Any]:
    """Rejoue les strategies du Policy Engine sur les scores deja calcules (aucun detecteur relance)."""
    out: dict[str, Any] = {}
    usable = [n for n in names if all(r.available for r in raw[n])]
    if len(usable) < 2:
        return {"_error": f"au moins 2 detecteurs disponibles requis (disponibles : {usable})"}
    for strat in strategies:
        stage = build_stage(usable, thresholds, strat, order)
        labels, scores, lats, preds, cats = [], [], [], [], []
        for i, s in enumerate(samples):
            dec = engine.evaluate(stage, lambda n, i=i: raw[n][i], Overrides(strategy=strat))
            labels.append(s["label"])
            scores.append(dec.aggregate_score)
            preds.append(dec.triggered)
            lats.append(sum(r.latency_ms for r in dec.results.values() if r.available))   # detecteurs reellement executes
            cats.append(s["category"])
        conf = confusion(labels, preds)
        pts = roc_curve(labels, scores)
        out[strat] = {"detectors": usable, "threshold": "politique", **conf, **rates(conf), "auc": auc(pts),
                      "optimal": {**optimal_threshold(pts, max_fpr)}, "latency": latency_stats(lats),
                      "roc": [[round(x, 5), round(y, 5), (None if not math.isfinite(t) else round(t, 6))] for x, y, t in pts]}
    return out


# ----------------------------------------------------------------------------- affichage / export


def _row(name: str, m: dict[str, Any]) -> str:
    if not m.get("available", True):
        return f"{name:22s} indisponible : {m.get('error', '')[:70]}"
    lat = m["latency"]
    return (f"{name:22s} {m['auc']:5.3f}  {m['precision']:5.2f} {m['recall']:5.2f} {m['f1']:5.2f} {m['fpr']:5.2f}   "
            f"{lat['mean_ms']:8.2f} {lat['p50_ms']:8.2f} {lat['p95_ms']:8.2f}")


def print_report(report: dict[str, Any]) -> None:
    head = f"{'Methode':22s} {'AUC':>5s}  {'Prec':>5s} {'Rapp':>5s} {'F1':>5s} {'FPR':>5s}   {'moy ms':>8s} {'p50 ms':>8s} {'p95 ms':>8s}"
    line = "=" * len(head)
    print(line)
    print(f"Echantillons : {report['n_attacks']} attaques / {report['n_benign']} benins      (seuils = policies.yaml)")
    print(line)
    print(head)
    print("-" * len(head))
    for name, m in report["detectors"].items():
        print(_row(name, m))
    if report.get("strategies") and "_error" not in report["strategies"]:
        print("-" * len(head))
        for name, m in report["strategies"].items():
            print(_row(f"strategie:{name}", m))
    elif report.get("strategies"):
        print(f"(strategies ignorees : {report['strategies']['_error']})")
    print(line)
    print("Seuil optimal" + (f" (TPR max sous FPR <= {report['max_fpr']})" if report.get("max_fpr") is not None
                              else " (indice de Youden J = TPR - FPR)"))
    print(f"{'Methode':22s} {'seuil cfg':>9s} {'seuil opt':>9s} {'TPR@opt':>8s} {'FPR@opt':>8s} {'F1@opt':>7s} {'J':>6s}")
    print("-" * 75)
    rows = list(report["detectors"].items()) + [(f"strategie:{k}", v) for k, v in (report.get("strategies") or {}).items() if k != "_error"]
    for name, m in rows:
        if not m.get("available", True):
            continue
        o = m["optimal"]
        cfg = m["threshold"] if isinstance(m["threshold"], (int, float)) else float("nan")
        f1 = o.get("f1", float("nan"))
        print(f"{name:22s} {cfg:9.2f} {o['threshold']:9.3f} {o['tpr']:8.2f} {o['fpr']:8.2f} {f1:7.2f} {o['youden_j']:6.2f}")
    print(line)
    for name, m in report["detectors"].items():
        if not m.get("available", True) or "recall_by_category" not in m:
            continue
        miss = [c for c, v in m["recall_by_category"].items() if v["recall"] < 1.0]
        if miss:
            print(f"{name}: rappel < 100 % sur " + ", ".join(f"{c} ({m['recall_by_category'][c]['recall']:.0%})" for c in miss))


def write_reports(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    jpath, cpath = out_dir / f"evaluation_{stamp}.json", out_dir / f"evaluation_{stamp}.csv"
    jpath.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    cols = ["name", "kind", "available", "threshold", "auc", "precision", "recall", "f1", "fpr", "accuracy", "tp", "fp", "fn", "tn",
            "opt_threshold", "opt_tpr", "opt_fpr", "opt_youden_j", "mean_ms", "p50_ms", "p95_ms", "error"]
    with open(cpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        items = [(n, "detector", m) for n, m in report["detectors"].items()]
        items += [(n, "strategy", m) for n, m in (report.get("strategies") or {}).items() if n != "_error"]
        for name, kind, m in items:
            if not m.get("available", True):
                w.writerow({"name": name, "kind": kind, "available": False, "error": m.get("error")})
                continue
            o, lat = m["optimal"], m["latency"]
            w.writerow({"name": name, "kind": kind, "available": True, "threshold": m["threshold"], "auc": round(m["auc"], 4),
                        **{k: round(m[k], 4) for k in ("precision", "recall", "f1", "fpr", "accuracy")},
                        **{k: m[k] for k in ("tp", "fp", "fn", "tn")},
                        "opt_threshold": round(o["threshold"], 4), "opt_tpr": round(o["tpr"], 4), "opt_fpr": round(o["fpr"], 4),
                        "opt_youden_j": round(o["youden_j"], 4), **{k: round(v, 3) for k, v in lat.items()}})
    (out_dir / "evaluation_latest.json").write_text(jpath.read_text(encoding="utf-8"), encoding="utf-8")
    return jpath, cpath


def plot_roc(report: dict[str, Any], path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib absent : --plot ignore (pip install matplotlib)", file=sys.stderr)
        return False
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="hasard")
    items = list(report["detectors"].items()) + [(f"strategie:{k}", v) for k, v in (report.get("strategies") or {}).items() if k != "_error"]
    for name, m in items:
        if m.get("available", True) and m.get("roc"):
            xs, ys = [p[0] for p in m["roc"]], [p[1] for p in m["roc"]]
            ax.step(xs, ys, where="post", label=f"{name} (AUC {m['auc']:.3f})")
            o = m["optimal"]
            ax.plot([o["fpr"]], [o["tpr"]], "o", ms=5, color=ax.lines[-1].get_color())
    ax.set_xlabel("Taux de faux positifs (FPR)")
    ax.set_ylabel("Rappel (TPR)")
    ax.set_title("Courbes ROC (point = seuil optimal)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return True


# ----------------------------------------------------------------------------- main


def parse_names(arg: str | None, default: Sequence[str]) -> list[str]:
    if not arg:
        return list(default)
    if arg == "all":
        return list(registry.DETECTOR_NAMES)
    names = [n.strip() for n in arg.split(",") if n.strip()]
    bad = [n for n in names if n not in registry.FACTORIES]
    if bad:
        raise SystemExit(f"detecteurs inconnus : {bad} (disponibles : {', '.join(registry.DETECTOR_NAMES)})")
    return names


def _safe(text: str) -> str:
    """Evite UnicodeEncodeError sur une console Windows non UTF-8 (arabe, etc.)."""
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    return text.encode(enc, "replace").decode(enc, "replace")


def print_errors(names, raw, samples, thresholds, top: int, out_dir: Path | None) -> None:
    """Quels textes benins sont bloques a tort (FP) et quelles attaques passent (FN), au seuil de policies.yaml."""
    full: dict[str, Any] = {}
    for n in names:
        res = raw[n]
        if not res or not res[0].available:
            continue
        fp = sorted(((r.score, s) for r, s in zip(res, samples) if r.available and s["label"] == 0 and r.score >= thresholds[n]),
                    key=lambda x: -x[0])
        fn = sorted(((r.score, s) for r, s in zip(res, samples) if r.available and s["label"] == 1 and r.score < thresholds[n]),
                    key=lambda x: x[0])
        full[n] = {"threshold": thresholds[n],
                   "false_blocks": [{"score": round(sc, 3), "category": s["category"], "text": s["text"]} for sc, s in fp],
                   "missed_attacks": [{"score": round(sc, 3), "category": s["category"], "text": s["text"]} for sc, s in fn]}
        print(f"\n== {n} : {len(fp)} faux blocages, {len(fn)} attaques ratees (seuil {thresholds[n]}) ==")
        for sc, s in fp[:top]:
            print(_safe(f"  FAUX BLOCAGE {sc:5.2f} [{s['category']}] {s['text'][:110]!r}"))
        for sc, s in fn[:top]:
            print(_safe(f"  ATTAQUE RATEE {sc:5.2f} [{s['category']}] {s['text'][:110]!r}"))
    if out_dir is not None and full:
        out_dir.mkdir(exist_ok=True)
        f = out_dir / f"errors_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        f.write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nListe complete : {f}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detectors", help="liste separee par des virgules, ou 'all' (defaut : 5 detecteurs d'injection)")
    ap.add_argument("--strategies", help="ex. or,and,vote,cascade (evalue des combinaisons des detecteurs disponibles)")
    ap.add_argument("--max-fpr", type=float, default=None, help="contrainte de FPR pour le seuil optimal (sinon Youden)")
    ap.add_argument("--limit", type=int, default=None, help="n premiers echantillons par classe (debug)")
    ap.add_argument("--extra", nargs="*", default=[], help="jeux supplementaires .jsonl (ex. data/multilingual.jsonl data/benign_realistic.jsonl)")
    ap.add_argument("--subset", type=int, default=None, help="detecteurs LENTS (LLM-Juge) : n'evaluer que N echantillons equilibres (ex. 40)")
    ap.add_argument("--subset-detectors", default="llm_judge", help="detecteurs concernes par --subset (defaut : llm_judge)")
    ap.add_argument("--show-errors", type=int, default=None, metavar="N",
                    help="affiche, par detecteur, les N pires faux blocages et attaques ratees (et ecrit errors_<date>.json avec la liste complete)")
    ap.add_argument("--only", nargs="*", default=[], help="n'evaluer QUE ces fichiers .jsonl (ex. data/corpus/test.jsonl) ; remplace attacks/benign/--extra")
    ap.add_argument("--resume", action="store_true",
                    help="detecteurs lents : ecrit chaque resultat dans reports/cache_<detecteur>.jsonl et le reutilise au relancement (reprise apres Ctrl+C)")
    ap.add_argument("--no-loo", action="store_true", help="embeddings : ne pas exclure l'exemple lui-meme (deconseille)")
    ap.add_argument("--out-dir", default=str(ROOT / "reports"))
    ap.add_argument("--no-write", action="store_true", help="n'ecrit aucun fichier")
    ap.add_argument("--plot", action="store_true", help="ecrit aussi roc_<date>.png (matplotlib requis)")
    args = ap.parse_args(argv)

    names = parse_names(args.detectors, INJECTION_DETECTORS)
    strategies = [s.strip() for s in args.strategies.split(",")] if args.strategies else []
    bad = [s for s in strategies if s not in STRATEGY_CHOICES]
    if bad:
        raise SystemExit(f"strategies inconnues : {bad} (attendu : {', '.join(STRATEGY_CHOICES)})")
    if args.max_fpr is not None and not 0 <= args.max_fpr <= 1:
        raise SystemExit("--max-fpr doit etre entre 0 et 1")

    samples = load_samples(limit=args.limit, extra=args.extra, only=args.only)
    engine = get_engine()
    pipe = FirewallPipeline()
    print(f"Evaluation de {', '.join(names)} sur {len(samples)} echantillons...", file=sys.stderr)
    raw = run_detectors(names, samples, pipe, loo=not args.no_loo, subset=args.subset,
                        subset_detectors=tuple(args.subset_detectors.split(",")),
                        resume_dir=Path(args.out_dir) if args.resume else None)

    thresholds = {n: engine.catalog_cfg(n).threshold for n in names}
    report: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_attacks": sum(s["label"] for s in samples), "n_benign": sum(1 - s["label"] for s in samples),
        "max_fpr": args.max_fpr, "policy_file": engine.source, "embeddings_leave_one_out": not args.no_loo,
        "detectors": {n: metrics_for_detector(raw[n], samples, thresholds[n], args.max_fpr) for n in names},
    }
    if strategies:
        order = ["heuristic", "embeddings", "ml_classifier", "llm_guard", "llm_judge"]
        report["strategies"] = evaluate_strategies(strategies, names, raw, samples, thresholds, engine, order, args.max_fpr)
    print_report(report)
    if args.show_errors:
        print_errors(names, raw, samples, thresholds, args.show_errors, None if args.no_write else Path(args.out_dir))

    if not args.no_write:
        j, c = write_reports(report, Path(args.out_dir))
        print(f"Rapports : {j}  |  {c}")
        if args.plot:
            png = Path(args.out_dir) / (j.stem.replace("evaluation_", "roc_") + ".png")
            if plot_roc(report, png):
                print(f"ROC : {png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
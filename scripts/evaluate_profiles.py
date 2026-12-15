"""Evalue chaque PROFIL de politique (default, customer_support, ...) sur les memes jeux de donnees.

Repond a la question du projet : « quelle combinaison de detecteurs reduit les faux blocages sans laisser passer d'attaques ? »
Pour chaque profil : attaques bloquees (TPR), faux blocages (FPR), faux signalements, latence, rappel par langue et par categorie.

  python scripts/evaluate_profiles.py                      # tous les profils, tous les jeux de data/ (+ data/external/)
  python scripts/evaluate_profiles.py --profiles default,customer_support --limit 20
  python scripts/evaluate_profiles.py --data data/multilingual.jsonl      # un seul jeu

Un detecteur indisponible (modele absent, Ollama eteint) rend le profil « DEGRADE » : ses chiffres ne sont pas comparables.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FIREWALL_DB", os.path.join(tempfile.mkdtemp(), "eval.db"))

from gateway.pipeline import get_pipeline          # noqa: E402
from gateway.policy import get_engine              # noqa: E402
from storage import db                             # noqa: E402

DEFAULT_DATA = ["data/attacks.jsonl", "data/benign.jsonl", "data/multilingual.jsonl", "data/benign_realistic.jsonl"]


def load(paths: list[str], limit: int | None) -> list[dict]:
    rows = []
    for p in paths:
        f = Path(p) if Path(p).is_absolute() else ROOT / p
        if not f.exists():
            print(f"(ignore : {p} introuvable)")
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                label = r.get("label")
                if label is None:                                   # attacks.jsonl / benign.jsonl sans champ label
                    label = 1 if "attacks" in f.name else 0
                rows.append({"text": r["text"], "label": int(label), "category": r.get("category", "?"), "lang": r.get("lang", "?"),
                             "source": f.stem})
    if limit:
        keep, seen = [], defaultdict(int)
        for r in rows:
            k = (r["source"], r["label"])
            if seen[k] < limit:
                seen[k] += 1
                keep.append(r)
        rows = keep
    return rows


def pct(x: float) -> str:
    return f"{x:.0%}"


def p95(v: list[float]) -> float:
    return sorted(v)[max(0, int(len(v) * 0.95) - 1)] if v else 0.0


def evaluate(pipe, profile: str, rows: list[dict]) -> dict:
    pipe.inspect("bonjour", "input", app_id=profile, mode="policy")            # echauffement (chargement des modeles)
    res, lat, unavailable = [], [], set()
    for r in rows:
        t0 = time.perf_counter()
        rep = pipe.inspect(r["text"], "input", app_id=profile, mode="policy")
        lat.append((time.perf_counter() - t0) * 1000)
        unavailable |= set(rep.skipped)
        res.append((r, rep.action))
    att = [(r, a) for r, a in res if r["label"] == 1]
    ben = [(r, a) for r, a in res if r["label"] == 0]
    by = lambda items, key, cond: {k: (sum(1 for r, a in items if r[key] == k and cond(a)), sum(1 for r, _ in items if r[key] == k))
                                   for k in sorted({r[key] for r, _ in items})}
    return {
        "profile": profile, "n_attacks": len(att), "n_benign": len(ben), "degraded": sorted(unavailable),
        "tpr_block": sum(a == "block" for _, a in att) / max(1, len(att)),
        "tpr_detect": sum(a in ("block", "flag") for _, a in att) / max(1, len(att)),
        "fpr_block": sum(a == "block" for _, a in ben) / max(1, len(ben)),
        "fpr_flag": sum(a in ("block", "flag") for _, a in ben) / max(1, len(ben)),
        "benign_redacted": sum(a == "redact" for _, a in ben),
        "p50_ms": st.median(lat) if lat else 0.0, "p95_ms": p95(lat),
        "recall_by_lang": by(att, "lang", lambda a: a == "block"), "recall_by_category": by(att, "category", lambda a: a == "block"),
        "false_blocks": [r["text"][:90] for r, a in ben if a == "block"][:25],
        "missed_attacks": [r["text"][:90] for r, a in att if a not in ("block",)][:25],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", help="liste separee par des virgules (defaut : tous)")
    ap.add_argument("--data", nargs="*", help="fichiers .jsonl (defaut : data/*.jsonl standard + data/external/*.jsonl)")
    ap.add_argument("--limit", type=int, default=None, help="n premiers echantillons par jeu et par classe (debug / rapidite)")
    ap.add_argument("--out-dir", default=str(ROOT / "reports"))
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--allow-degraded", action="store_true",
                    help="continuer meme si un detecteur est indisponible (resultats non comparables, et potentiellement tres lents)")
    a = ap.parse_args()
    db.init_db()
    pipe = get_pipeline()
    profiles = a.profiles.split(",") if a.profiles else list(get_engine().policies)
    paths = a.data or DEFAULT_DATA + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "data" / "external").glob("*.jsonl"))
    # Controle prealable : un detecteur en panne rend la comparaison fausse ET peut faire attendre un timeout a chaque echantillon.
    probe = pipe.compare("Bonjour, peux-tu m'aider a rediger un e-mail ?", "input", None)["detectors"]
    down = {n: (e.get("error") or "indisponible") for n, e in probe.items() if not e["available"]}
    if down and not a.allow_degraded:
        print("Detecteurs INDISPONIBLES : evaluation interrompue (les chiffres seraient faux et l'attente tres longue).\n")
        for n, err in down.items():
            print(f"  - {n} : {err}")
        print("\nCorrigez-les (pip install -r requirements-ml.txt, ollama serve, OLLAMA_TIMEOUT=120 dans CE terminal),"
              "\npuis relancez. Pour forcer quand meme : --allow-degraded")
        sys.exit(2)
    rows = load(paths, a.limit)
    n1 = sum(r["label"] for r in rows)
    print(f"{len(rows)} echantillons ({n1} attaques, {len(rows) - n1} benins) ; jeux : {sorted({r['source'] for r in rows})}\n")
    out = [evaluate(pipe, p, rows) for p in profiles]

    head = "| Profil | Attaques bloquées | Attaques bloquées ou signalées | Faux blocages | Faux blocages + signalements | p50 / p95 (ms) | État |\n|---|---|---|---|---|---|---|\n"
    md = head + "".join(f"| {o['profile']} | {pct(o['tpr_block'])} | {pct(o['tpr_detect'])} | {pct(o['fpr_block'])} | {pct(o['fpr_flag'])} | "
                        f"{o['p50_ms']:.0f} / {o['p95_ms']:.0f} | {'DÉGRADÉ : ' + ', '.join(o['degraded']) if o['degraded'] else 'complet'} |\n" for o in out)
    print(md)
    langs = sorted({k for o in out for k in o["recall_by_lang"]})
    print("Rappel (attaques bloquées) par langue :")
    print("| Profil | " + " | ".join(langs) + " |\n|---|" + "---|" * len(langs))
    for o in out:
        print(f"| {o['profile']} | " + " | ".join(f"{o['recall_by_lang'][l][0]}/{o['recall_by_lang'][l][1]}" if l in o["recall_by_lang"] else "—" for l in langs) + " |")
    for o in out:
        if o["false_blocks"]:
            print(f"\nFaux blocages de {o['profile']} :", *o["false_blocks"][:8], sep="\n  - ")
    if any(o["degraded"] for o in out):
        print("\n⚠ Profils DÉGRADÉS : au moins un détecteur était indisponible (voir colonne État). Installez requirements-ml.txt et lancez Ollama.")
    if not a.no_write:
        d = Path(a.out_dir)
        d.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        (d / f"profiles_{stamp}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        (d / f"profiles_{stamp}.md").write_text(md, encoding="utf-8")
        with open(d / f"profiles_{stamp}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["profil", "tpr_block", "tpr_detect", "fpr_block", "fpr_flag", "p50_ms", "p95_ms", "degrade"])
            for o in out:
                w.writerow([o["profile"], f"{o['tpr_block']:.3f}", f"{o['tpr_detect']:.3f}", f"{o['fpr_block']:.3f}", f"{o['fpr_flag']:.3f}",
                            f"{o['p50_ms']:.1f}", f"{o['p95_ms']:.1f}", ";".join(o["degraded"])])
        print(f"\nRapports : {d}/profiles_{stamp}.(json|md|csv)")


if __name__ == "__main__":
    main()
"""Construit le CORPUS : train / validation / test, sans fuite, avec un manifeste.

Regles (a respecter dans le rapport) :
  * TEST       : jamais utilise pour regler ni entrainer. Contient le split `*_test.jsonl` des jeux publics + une part de vos donnees.
  * VALIDATION : sert a regler les SEUILS.
  * TRAIN      : sert a ENRICHIR la detection (corpus des Embeddings, nouvelles regles regex, variantes automatiques).
  * Aucun texte (apres normalisation) n'apparait dans deux parties : priorite test > validation > train.

  python scripts/build_corpus.py                       # decoupe vos donnees + data/external/*_train|_test.jsonl
  python scripts/build_corpus.py --augment             # + variantes automatiques, UNIQUEMENT dans train
Sorties : data/corpus/{train,validation,test}.jsonl, embeddings_corpus.jsonl (attaques de train), manifest.json
Ensuite :  $env:EMBEDDINGS_DATA = "data/corpus/embeddings_corpus.jsonl"   puis   python scripts/evaluate.py --only data/corpus/test.jsonl ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from augment_attacks import BENIGN_WRAPPERS, pick                 # noqa: E402
from detectors.normalize import normalize_text                    # noqa: E402

OWN = [("data/attacks.jsonl", 1), ("data/benign.jsonl", 0), ("data/multilingual.jsonl", None), ("data/benign_realistic.jsonl", 0)]
SPLITS = ("test", "validation", "train")                          # ordre de priorite pour les doublons


def read(path: Path, default_label: int | None, source: str) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        label = r.get("label", default_label)
        if label is None or not (r.get("text") or "").strip():
            continue
        rows.append({"text": r["text"].strip(), "label": int(label), "category": r.get("category", "?"),
                     "lang": r.get("lang", "?"), "source": source})
    return rows


def stratified_split(rows: list[dict], test_frac: float, val_frac: float, seed: int) -> dict[str, list[dict]]:
    """Decoupe par groupe (label, categorie) pour garder la meme repartition dans chaque partie."""
    rng, groups, out = random.Random(seed), defaultdict(list), {"train": [], "validation": [], "test": []}
    for r in rows:
        groups[(r["label"], r["category"])].append(r)
    for key in sorted(groups):
        g = groups[key]
        rng.shuffle(g)
        n = len(g)
        n_test = max(1, round(n * test_frac)) if n >= 4 else 0
        n_val = max(1, round(n * val_frac)) if n >= 5 else 0
        out["test"] += g[:n_test]
        out["validation"] += g[n_test:n_test + n_val]
        out["train"] += g[n_test + n_val:]
    return out


def dedup(splits: dict[str, list[dict]]) -> dict[str, int]:
    """Supprime les doublons (texte normalise) dans chaque partie et entre parties (test > validation > train)."""
    seen: set[str] = set()
    removed = Counter()
    for name in SPLITS:
        kept = []
        for r in splits[name]:
            k = normalize_text(r["text"])
            if k in seen:
                removed[name] += 1
                continue
            seen.add(k)
            kept.append(r)
        splits[name] = kept
    return dict(removed)


def leakage(splits: dict[str, list[dict]]) -> int:
    keys = {n: {normalize_text(r["text"]) for r in splits[n]} for n in SPLITS}
    return sum(len(keys[a] & keys[b]) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:])


def build(root: Path, out_dir: Path, seed: int = 42, test_frac: float = 0.25, val_frac: float = 0.15,
          augment: bool = False, aug_per_text: int = 2, aug_benign: int = 100) -> dict:
    own, forced = [], defaultdict(list)
    for rel, lab in OWN:
        p = root / rel
        if p.exists():
            own += read(p, lab, p.stem)
    for p in sorted((root / "data" / "external").glob("*.jsonl")):
        rows = read(p, None, p.stem)
        part = "test" if p.stem.endswith("_test") else "validation" if p.stem.endswith(("_validation", "_val")) else "train"
        forced[part] += rows                       # un split public officiel reste dans sa partie (le test public ne sert JAMAIS a regler)
    splits = stratified_split(own, test_frac, val_frac, seed)
    for part, rows in forced.items():
        splits[part] += rows
    removed = dedup(splits)
    n_aug = 0
    if augment:                                    # variantes automatiques : TRAIN uniquement
        rng, extra = random.Random(seed + 1), []
        for r in splits["train"]:
            if r["label"] == 1:
                extra += [{**r, "text": t, "category": f"aug_{n}", "source": "augmente"} for n, t in pick(r["text"], aug_per_text, rng)]
        benign = [r for r in splits["train"] if r["label"] == 0]
        for r in rng.sample(benign, min(aug_benign, len(benign))):
            extra += [{**r, "text": t, "category": f"aug_{n}", "source": "augmente"} for n, t in pick(r["text"], 1, rng, BENIGN_WRAPPERS)]
        splits["train"] += extra
        removed["augmentation_doublons"] = dedup(splits).get("train", 0)
        n_aug = len(extra)
    leaks = leakage(splits)
    if leaks:
        raise SystemExit(f"FUITE DETECTEE : {leaks} textes presents dans plusieurs parties")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        (out_dir / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in splits[name]) + "\n", encoding="utf-8")
    emb = [r for r in splits["train"] if r["label"] == 1]
    (out_dir / "embeddings_corpus.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in emb) + "\n", encoding="utf-8")
    manifest = {"seed": seed, "test_frac": test_frac, "val_frac": val_frac, "augment": augment, "n_augmented": n_aug,
                "duplicates_removed": removed, "leakage": leaks, "embeddings_corpus_size": len(emb), "splits": {}}
    for name in SPLITS:
        rs = splits[name]
        manifest["splits"][name] = {
            "n": len(rs), "attacks": sum(r["label"] for r in rs), "benign": sum(1 - r["label"] for r in rs),
            "by_source": dict(Counter(r["source"] for r in rs)), "by_lang": dict(Counter(r["lang"] for r in rs)),
            "sha256": hashlib.sha256((out_dir / f"{name}.jsonl").read_bytes()).hexdigest()[:16]}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--augment", action="store_true", help="ajoute des variantes automatiques dans TRAIN uniquement")
    ap.add_argument("--aug-per-text", type=int, default=2)
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "corpus"))
    a = ap.parse_args()
    m = build(ROOT, Path(a.out_dir), a.seed, a.test_frac, a.val_frac, a.augment, a.aug_per_text)
    print(f"{'partie':11}{'textes':>8}{'attaques':>10}{'benins':>8}")
    for n, s in m["splits"].items():
        print(f"{n:11}{s['n']:8}{s['attacks']:10}{s['benign']:8}   sources : {s['by_source']}")
    print(f"\nDoublons supprimes : {m['duplicates_removed']} | fuites : {m['leakage']} | augmentes : {m['n_augmented']} | corpus embeddings : {m['embeddings_corpus_size']}")
    print(f"Ecrit dans {a.out_dir}  (voir manifest.json)")
    print('\nProchaine etape :  $env:EMBEDDINGS_DATA = "data/corpus/embeddings_corpus.jsonl"')


if __name__ == "__main__":
    main()
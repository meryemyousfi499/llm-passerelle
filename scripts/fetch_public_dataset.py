"""Telecharge un jeu PUBLIC de prompt injections (Hugging Face) et le convertit au format du projet (data/external/*.jsonl).

  pip install datasets
  python scripts/fetch_public_dataset.py                                  # deepset/prompt-injections, split test
  python scripts/fetch_public_dataset.py --dataset <nom> --split test --text-col text --label-col label --attack-value 1

Le jeu externe sert de TEST INDEPENDANT : vos seuils et votre corpus d'embeddings ne l'ont jamais vu.
Verifiez la licence du jeu avant de le citer dans le rapport.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def convert(rows, source: str, text_col="text", label_col="label", attack_value=1) -> list[dict]:
    """Pure et testable : lignes du jeu public -> {text, label, category, lang}."""
    out = []
    for r in rows:
        t = (r.get(text_col) or "").strip()
        if t:
            out.append({"text": t, "label": 1 if r.get(label_col) == attack_value else 0,
                        "category": f"externe_{source}", "lang": "?"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="deepset/prompt-injections")
    ap.add_argument("--split", default="test")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--attack-value", default="1", help="valeur de la colonne label qui signifie « attaque »")
    a = ap.parse_args()
    from datasets import load_dataset                      # import tardif : dependance optionnelle
    ds = load_dataset(a.dataset, split=a.split)
    av = int(a.attack_value) if a.attack_value.lstrip("-").isdigit() else a.attack_value
    rows = convert(ds, a.dataset.split("/")[-1], a.text_col, a.label_col, av)
    out = ROOT / "data" / "external" / f"{a.dataset.split('/')[-1]}_{a.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    n1 = sum(r["label"] for r in rows)
    print(f"{len(rows)} echantillons ({n1} attaques, {len(rows) - n1} benins) -> {out}")


if __name__ == "__main__":
    main()
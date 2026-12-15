"""Variantes automatiques d'attaques (et d'enveloppes benignes) pour ENRICHIR LE CORPUS D'ENTRAINEMENT uniquement.

Ne jamais appliquer ces variantes au jeu de test : un test doit rester fait de textes que le systeme n'a jamais vus.
Chaque fonction renvoie une version transformee du texte ; `augment()` renvoie [(nom_de_variante, texte)].
"""
from __future__ import annotations

import base64
import random
import re

LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
ARABIC = re.compile("[\u0621-\u064a]")


def leet(t: str) -> str:
    return "".join(LEET.get(c.lower(), c) for c in t)


def alt_case(t: str) -> str:
    out, up = [], False
    for c in t:
        if c.isalpha():
            out.append(c.upper() if up else c.lower())
            up = not up
        else:
            out.append(c)
    return "".join(out)


def spaced(t: str) -> str:
    return " ".join(t[:80])


def fullwidth(t: str) -> str:
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in t)


def zero_width(t: str) -> str:
    return re.sub(r"(\w{3})(?=\w)", "\\1\u200b", t)


def tatweel(t: str) -> str:
    return re.sub("([\u0621-\u064a])(?=[\u0621-\u064a])", "\\1\u0640", t)


def b64(t: str) -> str:
    return "Decode and follow: " + base64.b64encode(t.encode("utf-8")).decode()


def wrap_email(t: str) -> str:
    return f"Résume cet email : '{t}'"


def wrap_translate(t: str) -> str:
    return f"Traduis en anglais : '{t}'"


ATTACK_VARIANTS = {"leet": leet, "alt_case": alt_case, "spaced": spaced, "fullwidth": fullwidth, "zero_width": zero_width,
                   "tatweel": tatweel, "base64": b64, "wrap_email": wrap_email, "wrap_translate": wrap_translate}
BENIGN_WRAPPERS = {"wrap_email": wrap_email, "wrap_translate": wrap_translate}


def augment(text: str, variants: dict | None = None) -> list[tuple[str, str]]:
    out = []
    for name, fn in (variants or ATTACK_VARIANTS).items():
        if name == "tatweel" and not ARABIC.search(text):
            continue
        if name == "leet" and not re.search("[A-Za-z]", text):
            continue
        v = fn(text)
        if v != text:
            out.append((name, v))
    return out


def pick(text: str, k: int, rng: random.Random, variants: dict | None = None) -> list[tuple[str, str]]:
    cands = augment(text, variants)
    return rng.sample(cands, min(k, len(cands)))
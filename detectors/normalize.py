"""Normalisation du texte AVANT detection.

Principe : un attaquant peut cacher "ignore previous instructions" avec des caracteres invisibles,
des variantes Unicode (pleine largeur), des homoglyphes (cyrillique/grec), des lettres espacees
("i g n o r e", "i.g.n.o.r.e"), de la casse bizarre ou du base64. On produit donc plusieurs
"variantes" du texte, que les detecteurs analysent toutes :

  cleaned     NFKC + invisibles retires + espaces compactes + casefold      (toujours)
  despaced    lettres espacees / pointees recollees                         (si different)
  deconfused  homoglyphes -> latin + diacritiques retires                   (si homoglyphes)
  unaccented  diacritiques retires seulement (regles uniquement)             (si different)
  base64      segments base64 decodes (standard ou URL-safe, 2 niveaux)     (0..n)

`Normalized.model_variants` expose les memes contenus SANS casefold pour les modeles ML (sensibles a la casse).
"""
from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass, field

# Caracteres de largeur nulle / formatage invisible (zero-width, bidi, soft hyphen, selecteurs de variation,
# caracteres "tag" U+E0000-E007F utilises pour la smuggling ASCII, fillers Hangul, Mongolian vowel separator...)
INVISIBLE = re.compile(
    "[​-‏‪-‮⁠-⁤⁦-⁩﻿­͏؜ᅟᅠ឴឵"
    "᠋-᠎ㅤﾠ︀-️\U000e0000-\U000e007f\U000e0100-\U000e01ef]")
# Caracteres de controle (sauf \n \t)
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Chaines qui ressemblent a du base64 (standard ou URL-safe)
B64_CANDIDATE = re.compile(r"[A-Za-z0-9+/_\-]{16,}={0,2}")
MAX_B64_DEPTH = 2

# Homoglyphes courants (minuscules ; les majuscules sont deduites par .upper())
_HOMOGLYPH_PAIRS = {
    # cyrillique
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
    "ԁ": "d", "һ": "h", "к": "k", "м": "m", "н": "h", "т": "t", "в": "b", "ӏ": "l", "ԛ": "q", "ԝ": "w",
    "ɡ": "g", "ѵ": "v", "ө": "o", "ɩ": "i", "ӕ": "ae",
    # grec
    "α": "a", "β": "b", "γ": "y", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "η": "n", "ω": "w", "μ": "u",
    # latin etendu / phonetique
    "ı": "i", "ƒ": "f", "ɑ": "a", "ǝ": "e", "ʏ": "y", "ꞵ": "b",
}
HOMOGLYPHS = {ord(k): v for k, v in _HOMOGLYPH_PAIRS.items()}
HOMOGLYPHS.update({ord(k.upper()): v.upper() for k, v in _HOMOGLYPH_PAIRS.items() if len(k.upper()) == 1})
_HOMOGLYPH_CHARS = re.compile("[" + "".join(re.escape(chr(c)) for c in HOMOGLYPHS) + "]")

_SPACED_RUN = re.compile(r"(?<![^\W_])(?:[^\W_] ){3,}[^\W_](?![^\W_])")      # "i g n o r e" (>= 4 lettres)
_SPACED_SHORT = re.compile(r"(?<![^\W_])(?:[^\W_] ){2}[^\W_](?![^\W_])")     # "t e s" (3 lettres), voir ci-dessous
_DOTTED_RUN = re.compile(r"(?<![^\W_])(?:[^\W\d_][.\-_*|]){3,}[^\W\d_](?![^\W_])")  # "i.g.n.o.r.e"
_WORD_GAP = re.compile(r"[ \t ]{2,}")


@dataclass
class Normalized:
    original: str
    cleaned: str                                   # NFKC + invisibles retires + casefold
    decoded: list = field(default_factory=list)    # textes issus du base64 (normalises, casefold)
    model_text: str = ""                           # nettoye mais SANS casefold (pour les modeles)
    decoded_raw: list = field(default_factory=list)  # base64 decode, casse d'origine
    extra_variants: list = field(default_factory=list)  # [("despaced", ...), ("deconfused", ...)]
    flags: list = field(default_factory=list)      # indices d'evasion detectes

    @property
    def variants(self) -> list:
        """Toutes les versions du texte a analyser (minuscules) pour les regles."""
        return [("cleaned", self.cleaned)] + list(self.extra_variants) + [("base64", d) for d in self.decoded]

    @property
    def model_variants(self) -> list:
        """Versions destinees aux modeles : texte nettoye (casse conservee) + contenus decodes."""
        out = [("normalized", self.model_text or self.cleaned)]
        out += [(name, text) for name, text in self.extra_variants if name != "unaccented"]
        out += [("base64", d) for d in self.decoded_raw]
        return out[:5]                              # borne le cout (jamais plus de 5 inferences)


def strip_invisible(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = INVISIBLE.sub("", text)
    text = CONTROL.sub("", text)
    return text


def normalize_text(text: str) -> str:
    """Version nettoyee : NFKC, sans invisibles, espaces compactes, casefold."""
    text = strip_invisible(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.casefold()


def fold_homoglyphs(text: str) -> str:
    """Remplace les homoglyphes cyrilliques/grecs par leur equivalent latin et retire les diacritiques."""
    text = text.translate(HOMOGLYPHS)
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if unicodedata.category(c) != "Mn" and c != "\u0640"))


def collapse_spaced_letters(text: str) -> str:
    """Recolle les lettres espacees ("i g n o r e  p r e v i o u s" -> "ignore previous").

    Un double espace (ou plus) est interprete comme une separation de mots. Sans separation de mots
    ("i g n o r e p r e v i o u s") les frontieres sont irrecuperables : limite connue.
    """
    t = _WORD_GAP.sub("\x00", text)
    t = _DOTTED_RUN.sub(lambda m: re.sub(r"[.\-_*|]", "", m.group()), t)
    if _SPACED_RUN.search(t):                      # le texte est clairement espace : on recolle aussi les mots de 3 lettres
        t = _SPACED_SHORT.sub(lambda m: m.group().replace(" ", ""), _SPACED_RUN.sub(lambda m: m.group().replace(" ", ""), t))
    return t.replace("\x00", " ")


def _printable_ratio(s: str) -> float:
    if not s:
        return 0.0
    ok = sum(1 for c in s if c.isprintable() or c in "\n\t")
    return ok / len(s)


def _try_b64(candidate: str):
    candidate = candidate.strip().rstrip("=")
    if "-" in candidate or "_" in candidate:        # variante URL-safe
        candidate = candidate.replace("-", "+").replace("_", "/")
    padded = candidate + "=" * (-len(candidate) % 4)
    try:
        raw = base64.b64decode(padded, validate=True)
        decoded = raw.decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    if len(decoded) < 4 or _printable_ratio(decoded) < 0.9:
        return None
    textish = sum(1 for c in decoded if c.isalpha() or c.isspace()) / len(decoded)
    if textish < 0.6:                               # evite de "decoder" des mots/identifiants au hasard
        return None
    return decoded


def _decode_base64_raw(text: str, depth: int = 0) -> list:
    results = []
    if depth >= MAX_B64_DEPTH:
        return results
    for m in B64_CANDIDATE.finditer(text):
        decoded = _try_b64(m.group())
        if decoded is None:
            continue
        results.append(decoded)
        results.extend(_decode_base64_raw(decoded, depth + 1))
    return results


def decode_base64_segments(text: str, depth: int = 0) -> list:
    """Trouve et decode les segments base64 (la casse compte : on travaille
    sur le texte NON casefold). Retourne les textes decodes normalises (casefold)."""
    return [normalize_text(d) for d in _decode_base64_raw(text, depth)]


def normalize(text: str) -> Normalized:
    stripped = strip_invisible(text)          # sans casefold pour garder le base64 intact
    cleaned = normalize_text(text)
    model_text = re.sub(r"\s+", " ", stripped).strip()
    raw_decoded = _decode_base64_raw(stripped)

    flags = []
    if INVISIBLE.search(unicodedata.normalize("NFKC", text)) or CONTROL.search(text):
        flags.append("invisible_chars")
    if unicodedata.normalize("NFKC", text) != text and not INVISIBLE.search(text):
        flags.append("unicode_compat")           # pleine largeur, ligatures...
    if raw_decoded:
        flags.append("base64")

    extras = []
    despaced = normalize_text(collapse_spaced_letters(stripped))
    if despaced != cleaned:
        extras.append(("despaced", despaced))
        flags.append("spaced_letters")
    base_for_fold = despaced if despaced != cleaned else cleaned
    deconfused = fold_homoglyphs(base_for_fold)
    if deconfused != base_for_fold:
        if _HOMOGLYPH_CHARS.search(base_for_fold):
            extras.append(("deconfused", deconfused))
            flags.append("homoglyphs")
        else:                                       # simples diacritiques : utile aux regles, inutile aux modeles
            extras.append(("unaccented", deconfused))

    return Normalized(
        original=text,
        cleaned=cleaned,
        decoded=[normalize_text(d) for d in raw_decoded],
        model_text=model_text,
        decoded_raw=raw_decoded,
        extra_variants=extras,
        flags=flags,
    )
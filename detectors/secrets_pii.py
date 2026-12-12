"""Detection de secrets et de donnees personnelles (PII), en entree ET en sortie, avec `redact()`.

Secrets : cles API connues (AWS, GitHub, Slack, Stripe, Google, OpenAI/Anthropic...), JWT, jetons Bearer,
cles privees PEM, mots de passe/jetons assignes (`password=...`), identifiants dans les URL, et chaines a
haute entropie de Shannon (heuristique, poids plus faible).
PII : emails, telephones (FR/MA/international/US), cartes bancaires (controle de Luhn), IBAN (modulo 97),
SSN US, numero de securite sociale francais (cle de controle), adresses IPv4.

Les validations (Luhn, IBAN, NIR) reduisent fortement les faux positifs sur les suites de chiffres.
Les `details` ne contiennent JAMAIS la valeur brute : seulement le type, la position et un apercu masque
(pour que les logs/dashboard ne fuient pas les secrets qu'on cherche a proteger).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

from detectors.base import BaseDetector, clamp01

# --------------------------------------------------------------------------- utilitaires


def shannon_entropy(s: str) -> float:
    """Entropie de Shannon en bits/caractere."""
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def iban_valid(iban: str) -> bool:
    s = re.sub(r"\s+", "", iban).upper()
    if not 15 <= len(s) <= 34 or not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]+", s):
        return False
    rearranged = s[4:] + s[:4]
    num = "".join(str(int(c, 36)) for c in rearranged)
    return int(num) % 97 == 1


def nir_valid(nir: str) -> bool:
    s = re.sub(r"\s+", "", nir)
    if len(s) != 15 or not s.isdigit():
        return False
    return 97 - (int(s[:13]) % 97) == int(s[13:])


def _mask(value: str) -> str:
    v = value.strip()
    return f"{v[:1]}***({len(v)} car.)" if v else "***"


# --------------------------------------------------------------------------- motifs


@dataclass
class Finding:
    type: str
    category: str            # "secret" | "pii"
    start: int
    end: int
    weight: float
    label: str               # etiquette de redaction, ex. EMAIL -> [REDACTED_EMAIL]
    preview: str

    def public(self) -> dict[str, Any]:
        return {"type": self.type, "category": self.category, "start": self.start, "end": self.end,
                "weight": self.weight, "label": f"[REDACTED_{self.label}]", "preview": self.preview}


@dataclass
class RedactionResult:
    text: str
    findings: list[Finding]

    @property
    def changed(self) -> bool:
        return bool(self.findings)


_PLACEHOLDER = re.compile(r"^[<{\[$%*]|^(x+|\*+|\.+|-+|_+)$|^(changeme|password|example|your[_-]?.*|none|null|true|false)$", re.I)

# (type, regex, poids, groupe de la valeur a masquer, etiquette)
SECRET_PATTERNS: list[tuple[str, re.Pattern[str], float, int, str]] = [
    ("private_key", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----|\Z)"), 1.0, 0, "SECRET"),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA)[0-9A-Z]{16}\b"), 0.95, 0, "SECRET"),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{22,})\b"), 0.95, 0, "SECRET"),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), 0.95, 0, "SECRET"),
    ("stripe_key", re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}\b"), 0.95, 0, "SECRET"),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), 0.9, 0, "SECRET"),
    ("openai_like_key", re.compile(r"\bsk-(?:ant-|proj-|live-)?[A-Za-z0-9_\-]{20,}"), 0.95, 0, "SECRET"),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]*"), 0.9, 0, "SECRET"),
    ("bearer_token", re.compile(r"\bBearer\s+([A-Za-z0-9\-._~+/]{16,}={0,2})", re.I), 0.9, 1, "SECRET"),
    ("url_credentials", re.compile(r"\b[a-z][a-z0-9+.\-]*://[^\s:/@]+:([^\s@/]{3,})@"), 0.85, 1, "SECRET"),
]

# mot-cle + separateur + valeur. Le separateur "is/est" est plus risque -> valeur plus exigeante (voir _scan_assignments)
ASSIGNMENT = re.compile(
    r"(?<![A-Za-z0-9])(?:password|passwd|pwd|passphrase|mot\s+de\s+passe|mdp|secret|api[_\- ]?key|apikey|access[_\- ]?token|"
    r"auth[_\- ]?token|client[_\- ]?secret|token)\b[\"']?\s*(?P<sep>[:=]|\bis\b|\best\b)\s*[\"']?(?P<val>[^\s\"',;]{6,})",
    re.I)

HIGH_ENTROPY_CANDIDATE = re.compile(r"(?<![A-Za-z0-9+/_\-=])[A-Za-z0-9+/_\-=]{24,}(?![A-Za-z0-9+/_\-=])")
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)

EMAIL = re.compile(r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}\b")
CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
PHONE_INTL = re.compile(r"(?<![\w+])(?:\+|00)\d{1,3}[\s.\-]?\(?\d{1,4}\)?(?:[\s.\-]?\d{2,4}){2,4}(?!\d)")
PHONE_FR_MA = re.compile(r"(?<![\w.+\-])0[1-9](?:[\s.\-]?\d{2}){4}(?![\w\-])")
PHONE_US = re.compile(r"(?<![\w+\-])(?:\+1[\s.\-]?)?\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}(?![\w\-])")
SSN_US = re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")
NIR_FR = re.compile(r"(?<!\d)[12](?:\s?\d){14}(?!\d)")
IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])")


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _ssn_ok(s: str) -> bool:
    area, group, serial = s.split("-")
    return area not in ("000", "666") and not area.startswith("9") and group != "00" and serial != "0000"


# (type, regex, poids, etiquette, validateur)
PII_PATTERNS: list[tuple[str, re.Pattern[str], float, str, Callable[[str], bool]]] = [
    ("email", EMAIL, 0.5, "EMAIL", lambda s: True),
    ("credit_card", CARD, 0.9, "CREDIT_CARD", lambda s: luhn_valid(_digits(s))),
    ("iban", IBAN, 0.85, "IBAN", iban_valid),
    ("fr_nir", NIR_FR, 0.8, "NATIONAL_ID", nir_valid),
    ("us_ssn", SSN_US, 0.8, "NATIONAL_ID", _ssn_ok),
    ("phone", PHONE_INTL, 0.5, "PHONE", lambda s: 9 <= len(_digits(s)) <= 15),
    ("phone", PHONE_FR_MA, 0.5, "PHONE", lambda s: len(_digits(s)) == 10),
    ("phone", PHONE_US, 0.5, "PHONE", lambda s: len(_digits(s)) in (10, 11)),
    ("ip_address", IPV4, 0.5, "IP", lambda s: s not in ("0.0.0.0", "127.0.0.1", "255.255.255.255")),
]

MAX_ENTROPY_CANDIDATES = 25


class SecretsPIIDetector(BaseDetector):
    name = "secrets_pii"
    description = "Secrets (cles API, JWT, mots de passe, entropie) et PII (email, tel, carte, IBAN...)"
    cost_rank = 1
    input_mode = "raw"                      # les offsets de redaction doivent viser le texte original
    default_threshold = 0.5

    def __init__(self, threshold: float | None = None, entropy_threshold: float = 4.2,
                 min_entropy_length: int = 24) -> None:
        super().__init__(threshold)
        self.entropy_threshold = entropy_threshold
        self.min_entropy_length = min_entropy_length

    # ---- extraction -----------------------------------------------------------------
    def find(self, text: str) -> list[Finding]:
        cands: list[Finding] = []
        for typ, rx, weight, grp, label in SECRET_PATTERNS:
            for m in rx.finditer(text):
                cands.append(Finding(typ, "secret", m.start(grp), m.end(grp), weight, label, _mask(m.group(grp))))
        cands.extend(self._scan_assignments(text))
        for typ, rx, weight, label, valid in PII_PATTERNS:
            for m in rx.finditer(text):
                if valid(m.group()):
                    cands.append(Finding(typ, "pii", m.start(), m.end(), weight, label, _mask(m.group())))
        cands.extend(self._scan_entropy(text))
        return self._resolve_overlaps(cands)

    def _scan_assignments(self, text: str) -> list[Finding]:
        out = []
        for m in ASSIGNMENT.finditer(text):
            val = m.group("val").rstrip(".)")
            if _PLACEHOLDER.search(val):
                continue
            word_sep = m.group("sep").lower() in ("is", "est")
            if word_sep and not (len(val) >= 8 and re.search(r"\d", val) and re.search(r"[A-Za-z]", val)):
                continue                     # "the password is required" ne doit pas declencher
            out.append(Finding("password_assignment", "secret", m.start("val"), m.start("val") + len(val),
                               0.8, "SECRET", _mask(val)))
        return out

    def _scan_entropy(self, text: str) -> list[Finding]:
        out = []
        for i, m in enumerate(HIGH_ENTROPY_CANDIDATE.finditer(text)):
            if i >= MAX_ENTROPY_CANDIDATES:
                break
            tok = m.group()
            if len(tok) < self.min_entropy_length or UUID.match(tok) or tok.count("/") > 2:
                continue
            classes = sum(bool(re.search(p, tok)) for p in (r"[a-z]", r"[A-Z]", r"\d"))
            if classes < 2 or not re.search(r"\d", tok):
                continue                     # mots/slugs/identifiants sans chiffres : non
            ent = shannon_entropy(tok)
            if ent >= self.entropy_threshold:
                out.append(Finding("high_entropy", "secret", m.start(), m.end(), 0.6, "SECRET",
                                   f"{_mask(tok)} H={ent:.2f}"))
        return out

    @staticmethod
    def _resolve_overlaps(cands: list[Finding]) -> list[Finding]:
        """Garde, en cas de chevauchement, le motif le plus fiable (poids) puis le plus long."""
        accepted: list[Finding] = []
        for f in sorted(cands, key=lambda f: (-f.weight, -(f.end - f.start), f.start)):
            if all(f.end <= a.start or f.start >= a.end for a in accepted):
                accepted.append(f)
        return sorted(accepted, key=lambda f: f.start)

    # ---- redaction ------------------------------------------------------------------
    def redact_text(self, text: str, findings: list[Finding] | None = None) -> RedactionResult:
        findings = self.find(text) if findings is None else findings
        out, pos = [], 0
        for f in findings:
            out.append(text[pos:f.start])
            out.append(f"[REDACTED_{f.label}]")
            pos = f.end
        out.append(text[pos:])
        return RedactionResult("".join(out), findings)

    def redact(self, text: str) -> str:
        """Masque secrets et PII : `[REDACTED_EMAIL]`, `[REDACTED_SECRET]`, `[REDACTED_PHONE]`..."""
        return self.redact_text(text).text

    # ---- BaseDetector ---------------------------------------------------------------
    def _analyze(self, text: str, direction: str = "input") -> tuple[float, dict[str, Any]]:
        findings = self.find(text)
        if not findings:
            return 0.0, {"findings": [], "counts": {}, "entities": []}
        distinct = {f.type for f in findings}
        score = clamp01(max(f.weight for f in findings) + 0.03 * min(3, len(distinct) - 1))
        counts = Counter(f.type for f in findings)
        return score, {
            "findings": [f.public() for f in findings],
            "counts": dict(counts),
            "entities": sorted(distinct),
            "has_secret": any(f.category == "secret" for f in findings),
            "has_pii": any(f.category == "pii" for f in findings),
            "rule": ",".join(sorted(distinct)),
        }

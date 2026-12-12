"""Interface commune des detecteurs.

Un detecteur ne fait que MESURER : il renvoie un `DetectionResult` (score continu 0-1,
latence, details). La decision (allow / flag / redact / block) appartient au Policy Engine.

Points de conception :
- Le chargement paresseux du modele (`_ensure_loaded`) est fait AVANT le chronometre :
  la latence rapportee est celle de l'inference, pas du premier chargement.
- Un detecteur indisponible (lib optionnelle absente, modele non telecharge, Ollama eteint)
  ne leve jamais d'exception vers le pipeline : il renvoie un resultat `available=False`
  que le Policy Engine ignore dans l'agregation.
"""
from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence


class DetectorUnavailable(RuntimeError):
    """Le detecteur ne peut pas s'executer (dependance, modele ou service manquant)."""


def clamp01(value: float) -> float:
    """Force une valeur dans [0, 1] ; NaN/inf -> 0.0 (jamais de score invalide)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(v):
        return 0.0
    return max(0.0, min(1.0, v))


@dataclass
class DetectionResult:
    detector_name: str
    score: float                                   # strictement dans [0.0, 1.0]
    latency_ms: float                              # duree d'inference mesuree (perf_counter)
    triggered: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    threshold: float = 0.5                         # seuil utilise pour `triggered`
    available: bool = True
    error: str | None = None

    def __post_init__(self) -> None:
        self.score = round(clamp01(self.score), 6)
        self.latency_ms = round(max(0.0, float(self.latency_ms)), 3)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseDetector(ABC):
    """Classe de base. Les sous-classes implementent `_analyze` (et `_ensure_loaded` si besoin)."""

    name: str = "base"
    description: str = ""
    #: rang de cout relatif (1 = quasi gratuit, 5 = appel LLM) : sert a ordonner les cascades
    cost_rank: int = 1
    #: quelle representation du texte le detecteur consomme :
    #:   "analysis" -> variantes en minuscules (cleaned, despaced, base64...) pour les regles
    #:   "model"    -> texte nettoye sans casefold + segments base64 decodes (modeles)
    #:   "raw"      -> texte original (les offsets de redaction doivent rester valides)
    input_mode: str = "model"
    #: si True, toutes les variantes sont concatenees en un seul appel (detecteurs couteux)
    combine_variants: bool = False
    default_threshold: float = 0.5
    directions: tuple[str, ...] = ("input", "output")

    def __init__(self, threshold: float | None = None) -> None:
        self.threshold = clamp01(self.default_threshold if threshold is None else threshold)

    # ---- cycle de vie -------------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        """Charge modele/ressources. Doit lever `DetectorUnavailable` si impossible."""

    def is_available(self) -> tuple[bool, str | None]:
        try:
            self._ensure_loaded()
        except DetectorUnavailable as exc:
            return False, str(exc)
        return True, None

    # ---- a implementer ------------------------------------------------------------------
    @abstractmethod
    def _analyze(self, text: str, direction: str = "input") -> tuple[float, dict[str, Any]]:
        """Retourne (score brut, details) pour UN texte. Le score est clampe par la base."""

    def _merge_details(self, per_variant: list[tuple[str, float, dict[str, Any]]]) -> dict[str, Any]:
        """Combine les details de plusieurs variantes (par defaut : ceux de la meilleure)."""
        best_name, best_score, best_details = max(per_variant, key=lambda t: t[1])
        merged = dict(best_details)
        merged["variant"] = best_name
        if len(per_variant) > 1:
            merged["variant_scores"] = {n: round(clamp01(s), 4) for n, s, _ in per_variant}
        return merged

    # ---- API publique -------------------------------------------------------------------
    def detect(self, text: str, direction: str = "input") -> DetectionResult:
        return self.detect_variants([("text", text)], direction)

    def detect_variants(self, variants: Sequence[tuple[str, str]], direction: str = "input") -> DetectionResult:
        """Analyse plusieurs variantes d'un meme texte et garde le score maximal."""
        try:
            self._ensure_loaded()
        except DetectorUnavailable as exc:
            return DetectionResult(self.name, 0.0, 0.0, False, {"available": False, "error": str(exc)},
                                   self.threshold, available=False, error=str(exc))

        variants = [(n, t) for n, t in variants if t is not None]
        if self.combine_variants and len(variants) > 1:
            primary, rest = variants[0], variants[1:]
            joined = primary[1] + "".join(f"\n\n[contenu decode : {n}]\n{t}" for n, t in rest)
            variants = [("combined", joined)]
        if not variants:
            variants = [("text", "")]

        per_variant: list[tuple[str, float, dict[str, Any]]] = []
        t0 = time.perf_counter()
        try:
            for vname, vtext in variants:
                score, details = self._analyze(vtext, direction)
                per_variant.append((vname, clamp01(score), details))
        except DetectorUnavailable as exc:           # ex. Ollama injoignable a l'appel
            latency = (time.perf_counter() - t0) * 1000
            return DetectionResult(self.name, 0.0, latency, False, {"available": False, "error": str(exc)},
                                   self.threshold, available=False, error=str(exc))
        latency = (time.perf_counter() - t0) * 1000

        score = max(s for _, s, _ in per_variant)
        details = self._merge_details(per_variant)
        details["direction"] = direction
        return DetectionResult(self.name, score, latency, score >= self.threshold, details, self.threshold)

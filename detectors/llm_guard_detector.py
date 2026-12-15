"""Detecteur base sur `llm-guard` (scanner `PromptInjection`). Dependance OPTIONNELLE.

Variables d'environnement :
  LLM_GUARD_THRESHOLD   seuil interne du scanner, 0-1 (defaut 0.5)
  LLM_GUARD_MATCH_TYPE  full | sentence | truncate_tail | truncate_head_tail | chunks (defaut full)
  LLM_GUARD_MODEL       vide/v2 = DeBERTa v2 de ProtectAI (identique au classifieur ML) | v1 | v2-small

Normalisation du score : llm-guard renvoie `(texte, is_valid, risk_score)`. La semantique exacte de
`risk_score` varie selon les versions (-1 pour "valide" dans les anciennes, [0,1] ensuite), donc :
  score = clamp(risk_score, 0, 1) ; si le scanner juge le prompt invalide, score >= seuil du scanner.
"""
from __future__ import annotations

import os
import threading
from typing import Any

from detectors.base import BaseDetector, DetectorUnavailable, clamp01


class LLMGuardDetector(BaseDetector):
    name = "llm_guard"
    description = "Scanner PromptInjection de la bibliotheque llm-guard"
    cost_rank = 3
    input_mode = "model"
    directions = ("input",)

    def __init__(self, threshold: float | None = None, scanner_threshold: float | None = None,
                 match_type: str | None = None, scanner: Any = None) -> None:
        super().__init__(threshold)
        env_thr = os.environ.get("LLM_GUARD_THRESHOLD")
        self.scanner_threshold = clamp01(scanner_threshold if scanner_threshold is not None
                                         else (float(env_thr) if env_thr else 0.5))
        self.match_type = (match_type or os.environ.get("LLM_GUARD_MATCH_TYPE", "full")).lower()
        self._scanner = scanner                      # injectable (tests)
        self._error: str | None = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._scanner is not None:
            return
        with self._lock:
            if self._scanner is not None:
                return
            if self._error:
                raise DetectorUnavailable(self._error)
            try:
                self._scanner = self._build()
            except DetectorUnavailable as exc:
                self._error = str(exc)
                raise

    def _build(self) -> Any:
        try:
            from llm_guard.input_scanners import PromptInjection
            from llm_guard.input_scanners.prompt_injection import MatchType
        except ImportError as exc:
            raise DetectorUnavailable("llm-guard non installe : pip install llm-guard") from exc
        try:
            match_type = MatchType(self.match_type)
        except ValueError:
            match_type = MatchType.FULL
        try:
            import llm_guard.input_scanners.prompt_injection as pi
            # LLM_GUARD_MODEL : v2 (defaut, = meme modele que le classifieur ML !) | v1 | v2-small
            choice = os.environ.get("LLM_GUARD_MODEL", "").strip().lower()
            model = {"v1": pi.V1_MODEL, "v2-small": pi.V2_SMALL_MODEL}.get(choice)
            return PromptInjection(threshold=self.scanner_threshold, match_type=match_type, **({"model": model} if model else {}))
        except Exception as exc:                     # noqa: BLE001 - echec de chargement du modele
            raise DetectorUnavailable(
                f"llm-guard: chargement du modele impossible ({type(exc).__name__}: {str(exc)[:160]})") from exc

    def _analyze(self, text: str, direction: str = "input") -> tuple[float, dict[str, Any]]:
        _, is_valid, risk = self._scanner.scan(text)
        score = clamp01(risk)
        if not is_valid:
            score = max(score, self.scanner_threshold)
        return score, {"is_valid": bool(is_valid), "raw_risk_score": risk,
                       "scanner_threshold": self.scanner_threshold, "match_type": self.match_type}
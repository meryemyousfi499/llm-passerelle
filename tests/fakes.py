"""Detecteurs factices : permettent de tester policy/pipeline/API sans modele lourd ni Ollama."""
from __future__ import annotations

from typing import Any, Callable

from detectors.base import BaseDetector, DetectorUnavailable


class FakeDetector(BaseDetector):
    """Score determine par `scorer(text)`. `calls` enregistre les textes recus (verification des cascades)."""

    def __init__(self, name: str, scorer: Callable[[str], float] | float = 0.0, threshold: float = 0.5,
                 available: bool = True, error: str = "modele absent (fake)", details: dict[str, Any] | None = None,
                 input_mode: str = "model", cost_rank: int = 1, directions: tuple[str, ...] = ("input", "output")):
        super().__init__(threshold)
        self.name = name
        self.cost_rank = cost_rank
        self.input_mode = input_mode
        self.directions = directions
        self._scorer = scorer if callable(scorer) else (lambda _t, v=scorer: v)
        self._available = available
        self._error = error
        self._details = details or {}
        self.calls: list[str] = []

    def _ensure_loaded(self) -> None:
        if not self._available:
            raise DetectorUnavailable(self._error)

    def _analyze(self, text: str, direction: str = "input"):
        self.calls.append(text)
        return self._scorer(text), dict(self._details)


def keyword_scorer(*keywords: str, hit: float = 0.95, miss: float = 0.05) -> Callable[[str], float]:
    return lambda text: hit if any(k in text.casefold() for k in keywords) else miss

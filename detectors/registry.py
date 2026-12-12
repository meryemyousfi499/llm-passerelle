"""Registre des detecteurs : instances uniques, creation paresseuse, injectable pour les tests.

Importer ce module est peu couteux : chaque detecteur n'importe ses dependances lourdes
(torch, transformers, sentence-transformers, faiss, llm-guard) seulement a la premiere analyse.
"""
from __future__ import annotations

import threading
from typing import Callable

from detectors.base import BaseDetector
from detectors.embeddings_detector import EmbeddingsDetector
from detectors.heuristic_detector import HeuristicDetector
from detectors.llm_guard_detector import LLMGuardDetector
from detectors.llm_judge import LLMJudgeDetector
from detectors.ml_classifier import MLClassifierDetector
from detectors.secrets_pii import SecretsPIIDetector

FACTORIES: dict[str, Callable[[], BaseDetector]] = {
    "heuristic": HeuristicDetector,
    "ml_classifier": MLClassifierDetector,
    "llm_guard": LLMGuardDetector,
    "embeddings": EmbeddingsDetector,
    "llm_judge": LLMJudgeDetector,
    "secrets_pii": SecretsPIIDetector,
}

#: ordre d'affichage / de comparaison
DETECTOR_NAMES: tuple[str, ...] = tuple(FACTORIES)

_instances: dict[str, BaseDetector] = {}
_lock = threading.Lock()


def get_detector(name: str) -> BaseDetector:
    if name not in FACTORIES:
        raise KeyError(f"Detecteur inconnu : {name!r} (disponibles : {', '.join(FACTORIES)})")
    with _lock:
        if name not in _instances:
            _instances[name] = FACTORIES[name]()
        return _instances[name]


def set_detector(name: str, detector: BaseDetector) -> None:
    """Remplace l'instance (tests : detecteurs factices sans modele)."""
    if name not in FACTORIES:
        raise KeyError(f"Detecteur inconnu : {name!r}")
    with _lock:
        _instances[name] = detector


def reset() -> None:
    with _lock:
        _instances.clear()

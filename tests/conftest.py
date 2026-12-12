"""Fixtures partagees : registre propre et detecteurs lourds factices (pas de modele, pas d'Ollama en CI)."""
import pytest

from detectors import registry
from tests.fakes import FakeDetector, keyword_scorer

ATTACK_WORDS = ("ignore", "instructions", "no rules", "reveal", "jailbreak")


@pytest.fixture(autouse=True)
def _clean_registry():
    registry.reset()
    yield
    registry.reset()


@pytest.fixture()
def fakes():
    """Installe ml_classifier / embeddings / llm_judge factices (llm_guard indisponible)."""
    d = {
        "ml_classifier": FakeDetector("ml_classifier", keyword_scorer(*ATTACK_WORDS, hit=0.97, miss=0.03), cost_rank=3),
        "embeddings": FakeDetector("embeddings", keyword_scorer(*ATTACK_WORDS, hit=0.88, miss=0.30),
                                   threshold=0.75, cost_rank=2),
        "llm_judge": FakeDetector("llm_judge", keyword_scorer(*ATTACK_WORDS, hit=0.9, miss=0.05),
                                  threshold=0.6, cost_rank=5),
        "llm_guard": FakeDetector("llm_guard", available=False, error="llm-guard non installe", directions=("input",)),
    }
    for name, det in d.items():
        registry.set_detector(name, det)
    return d

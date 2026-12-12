"""Enveloppe BaseDetector autour du detecteur par regles existant (`detectors/injection.py`)."""
from __future__ import annotations

from typing import Any

from detectors.base import BaseDetector
from detectors.injection import detect_all


class HeuristicDetector(BaseDetector):
    name = "heuristic"
    description = "Regles regex EN/FR/ES/DE appliquees a toutes les variantes normalisees"
    cost_rank = 1
    input_mode = "analysis"
    default_threshold = 0.5

    def _analyze(self, text: str, direction: str = "input") -> tuple[float, dict[str, Any]]:
        rules = detect_all(text)
        return (1.0 if rules else 0.0), {"rules": rules, "rule": rules[0] if rules else None}

    def _merge_details(self, per_variant):
        matches = [{"rule": r, "variant": name} for name, _, d in per_variant for r in d.get("rules", [])]
        return {
            "matches": matches,
            "rules": sorted({m["rule"] for m in matches}),
            "rule": matches[0]["rule"] if matches else None,
            "variant": matches[0]["variant"] if matches else None,
        }

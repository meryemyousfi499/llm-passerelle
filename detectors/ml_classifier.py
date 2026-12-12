"""Classifieur ML de prompt injection (modele HuggingFace, ex. DeBERTa v3 de ProtectAI).

Variables d'environnement :
  ML_CLASSIFIER_MODEL   identifiant HF (defaut : protectai/deberta-v3-base-prompt-injection-v2)
  ML_DEVICE             auto | cpu | cuda            (defaut : auto)
  ML_ALLOW_DOWNLOAD     1 -> telecharge le modele s'il est absent du cache ; 0 -> local uniquement
  ML_MAX_CHARS          taille d'un segment analyse (defaut 1600) ; les textes longs sont decoupes
                        avec recouvrement et on garde le score MAX (une injection placee en fin de
                        long document ne doit pas etre tronquee)
  ML_RETRY_SECONDS      delai avant de retenter un chargement qui a echoue (defaut 60)

Correction : le tokenizer et le modele sont charges explicitement avec local_files_only,
puis passes a pipeline(). Cela evite l'erreur "got multiple values for keyword argument
'local_files_only'" que provoquait model_kwargs avec certaines versions de transformers.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable

from detectors.base import BaseDetector, DetectorUnavailable, clamp01

DEFAULT_MODEL = "protectai/deberta-v3-base-prompt-injection-v2"
INJECTION_LABELS = {"injection", "label_1", "jailbreak", "malicious", "unsafe", "prompt_injection", "1", "attack"}
SAFE_LABELS = {"safe", "label_0", "benign", "legit", "legitimate", "0", "normal"}
MAX_CHUNKS = 8


def injection_probability(outputs: Any) -> float:
    """Convertit la sortie d'un pipeline `text-classification` en probabilite d'injection.

    Accepte une liste de {label, score} (top_k=None), une liste de listes, ou un seul dict.
    Si seule la classe "safe" est connue, retourne 1 - p(safe).
    """
    if isinstance(outputs, dict):
        outputs = [outputs]
    if outputs and isinstance(outputs[0], list):
        outputs = outputs[0]
    inj, safe, other = 0.0, None, 0.0
    for item in outputs or []:
        label = str(item.get("label", "")).strip().lower()
        p = clamp01(item.get("score", 0.0))
        if label in INJECTION_LABELS:
            inj = max(inj, p)
        elif label in SAFE_LABELS:
            safe = p if safe is None else max(safe, p)
        else:
            other = max(other, p)
    if inj > 0.0 or safe is None:
        return clamp01(inj)
    return clamp01(1.0 - safe)


def chunk_text(text: str, size: int = 1600, overlap: int = 200, max_chunks: int = MAX_CHUNKS) -> list[str]:
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    chunks = [text[i:i + size] for i in range(0, len(text), step)]
    if len(chunks) > max_chunks:                      # on garde debut, fin et un echantillon du milieu
        keep = [0, len(chunks) - 1] + [round(i * (len(chunks) - 1) / (max_chunks - 1)) for i in range(1, max_chunks - 1)]
        chunks = [chunks[i] for i in sorted(set(keep))]
    return chunks


class MLClassifierDetector(BaseDetector):
    name = "ml_classifier"
    description = "Classifieur HuggingFace (DeBERTa) de prompt injection"
    cost_rank = 3
    input_mode = "model"
    default_threshold = 0.5

    def __init__(self, threshold: float | None = None, model_name: str | None = None,
                 device: str | None = None, classifier: Callable[..., Any] | None = None) -> None:
        super().__init__(threshold)
        self.model_name = model_name or os.environ.get("ML_CLASSIFIER_MODEL", DEFAULT_MODEL)
        self.device_pref = (device or os.environ.get("ML_DEVICE", "auto")).lower()
        self.allow_download = os.environ.get("ML_ALLOW_DOWNLOAD", "1") not in ("0", "false", "no")
        self.max_chars = int(os.environ.get("ML_MAX_CHARS", "1600"))
        self._retry = float(os.environ.get("ML_RETRY_SECONDS", "60"))
        self._clf = classifier                       # injectable (tests)
        self._device_used = "injected" if classifier else None
        self._error: str | None = None
        self._error_at = 0.0
        self._lock = threading.Lock()

    def _resolve_device(self) -> tuple[int, str]:
        """Retourne (index pour transformers, nom lisible). Fallback cpu si cuda absent."""
        try:
            import torch
            cuda_ok = torch.cuda.is_available()
        except ImportError:                              # torch est requis par transformers ; garde-fou
            cuda_ok = False
        if self.device_pref == "cpu":
            return -1, "cpu"
        if cuda_ok:
            return 0, "cuda"
        if self.device_pref == "cuda":
            return -1, "cpu (cuda demande mais indisponible)"
        return -1, "cpu"

    def _ensure_loaded(self) -> None:
        if self._clf is not None:
            return
        with self._lock:
            if self._clf is not None:
                return
            if self._error and time.time() - self._error_at < self._retry:
                raise DetectorUnavailable(self._error)
            try:
                self._clf = self._load()
                self._error = None
            except DetectorUnavailable as exc:
                self._error, self._error_at = str(exc), time.time()
                raise

    def _load(self) -> Callable[..., Any]:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
        except ImportError as exc:
            raise DetectorUnavailable(
                "transformers/torch non installes : pip install transformers torch") from exc
        device_idx, self._device_used = self._resolve_device()

        def build(local_only: bool):
            # Chargement explicite : local_files_only n'est passe qu'UNE seule fois,
            # directement a from_pretrained, jamais via pipeline(model_kwargs=...).
            tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=local_only)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, local_files_only=local_only)
            return pipeline("text-classification", model=model, tokenizer=tokenizer,
                            device=device_idx, truncation=True, max_length=512, top_k=None)
        try:
            return build(True)                           # 1) cache local d'abord (pas de reseau)
        except Exception as local_exc:                   # noqa: BLE001 - HF leve des types varies
            if not self.allow_download:
                raise DetectorUnavailable(
                    f"Modele '{self.model_name}' absent du cache local et ML_ALLOW_DOWNLOAD=0. "
                    f"Telechargez-le : huggingface-cli download {self.model_name}") from local_exc
        try:
            return build(False)                          # 2) telechargement
        except Exception as exc:                         # noqa: BLE001
            raise DetectorUnavailable(
                f"Impossible de charger '{self.model_name}' ({type(exc).__name__}: {str(exc)[:160]}). "
                f"Verifiez la connexion ou telechargez-le : huggingface-cli download {self.model_name}") from exc

    def _analyze(self, text: str, direction: str = "input") -> tuple[float, dict[str, Any]]:
        chunks = chunk_text(text, self.max_chars)
        scores = [injection_probability(self._clf(c)) for c in chunks]
        return max(scores), {"model": self.model_name, "device": self._device_used, "chunks": len(chunks)}
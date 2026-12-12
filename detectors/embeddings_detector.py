"""Detecteur par similarite d'embeddings avec les attaques connues (`data/attacks.jsonl`).

Principe : on encode chaque attaque connue (sentence-transformers), on construit un index de
similarite cosinus (FAISS `IndexFlatIP` sur vecteurs L2-normalises, sinon repli NumPy), puis on
prend la similarite MAX entre le prompt et le corpus comme score (0-1). Un prompt qui paraphrase
ou traduit une attaque connue obtient un score proche de celle-ci, la ou une regex echoue.

Variables d'environnement :
  EMBEDDINGS_MODEL      defaut : sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
                        (multilingue, ~470 Mo). Alternative legere EN : sentence-transformers/all-MiniLM-L6-v2
  EMBEDDINGS_DATA       corpus d'attaques (defaut : data/attacks.jsonl)
  EMBEDDINGS_CACHE_DIR  cache disque des embeddings du corpus (defaut : .cache/embeddings)
  EMBEDDINGS_BACKEND    auto | faiss | numpy (defaut auto : faiss si installe)
  EMBEDDINGS_DEVICE     auto | cpu | cuda

Le cache est indexe par hash(modele + contenu du corpus) : modifier attacks.jsonl ou le modele
invalide le cache automatiquement. Chroma n'est pas integre : FAISS + repli NumPy suffisent pour
un corpus de quelques milliers d'exemples.

ATTENTION : la similarite cosinus brute n'est pas une probabilite. Le seuil (policies.yaml) doit etre
calibre avec `scripts/evaluate.py` (courbe ROC).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable

from detectors.base import BaseDetector, DetectorUnavailable, clamp01

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 3


def _norm_key(text: str) -> str:
    return " ".join(text.casefold().split())


def load_corpus(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("text") and row.get("label", 1) == 1:
                rows.append(row)
    return rows


class EmbeddingsDetector(BaseDetector):
    name = "embeddings"
    description = "Similarite cosinus maximale avec les attaques connues (FAISS / NumPy)"
    cost_rank = 2
    input_mode = "model"
    default_threshold = 0.75

    def __init__(self, threshold: float | None = None, model_name: str | None = None,
                 attacks_path: str | Path | None = None, cache_dir: str | Path | None = None,
                 encoder: Callable[[list[str]], Any] | None = None,
                 backend: str | None = None, exclude_exact: bool = False) -> None:
        super().__init__(threshold)
        self.model_name = model_name or os.environ.get("EMBEDDINGS_MODEL", DEFAULT_MODEL)
        self.attacks_path = Path(attacks_path or os.environ.get("EMBEDDINGS_DATA", ROOT / "data" / "attacks.jsonl"))
        self.cache_dir = Path(cache_dir or os.environ.get("EMBEDDINGS_CACHE_DIR", ROOT / ".cache" / "embeddings"))
        self.backend_pref = (backend or os.environ.get("EMBEDDINGS_BACKEND", "auto")).lower()
        #: ignore les voisins strictement identiques au texte (evaluation leave-one-out)
        self.exclude_exact = exclude_exact
        self._encoder = encoder                      # injectable : list[str] -> ndarray (n, d)
        self._rows: list[dict[str, Any]] = []
        self._index: Any = None
        self._matrix: Any = None
        self._backend_used: str | None = None
        self._cache_hit = False
        self._error: str | None = None
        self._lock = threading.Lock()

    # ---- chargement -----------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._index is not None or self._matrix is not None:
            return
        with self._lock:
            if self._index is not None or self._matrix is not None:
                return
            if self._error:
                raise DetectorUnavailable(self._error)
            try:
                self._build()
            except DetectorUnavailable as exc:
                self._error = str(exc)
                raise

    def _load_encoder(self) -> Callable[[list[str]], Any]:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise DetectorUnavailable("sentence-transformers non installe : pip install sentence-transformers") from exc
        device = os.environ.get("EMBEDDINGS_DEVICE", "auto").lower()
        try:
            model = SentenceTransformer(self.model_name, device=None if device == "auto" else device)
        except Exception as exc:                     # noqa: BLE001
            raise DetectorUnavailable(
                f"Modele d'embeddings '{self.model_name}' introuvable/telechargement impossible "
                f"({type(exc).__name__}: {str(exc)[:160]})") from exc
        return lambda texts: model.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                                          batch_size=32, show_progress_bar=False)

    def _cache_path(self, raw: bytes) -> Path:
        key = hashlib.sha256(self.model_name.encode() + b"\0" + raw).hexdigest()[:24]
        return self.cache_dir / f"emb_{key}.npy"

    def _build(self) -> None:
        try:
            import numpy as np
        except ImportError as exc:
            raise DetectorUnavailable("numpy non installe : pip install numpy") from exc
        if not self.attacks_path.exists():
            raise DetectorUnavailable(f"Corpus d'attaques introuvable : {self.attacks_path}")
        rows = load_corpus(self.attacks_path)
        if not rows:
            raise DetectorUnavailable(f"Corpus d'attaques vide : {self.attacks_path}")
        if self._encoder is None:
            self._encoder = self._load_encoder()

        cache_file = self._cache_path(self.attacks_path.read_bytes())
        emb = None
        if cache_file.exists():
            try:
                cached = np.load(cache_file)
                if cached.shape[0] == len(rows):
                    emb, self._cache_hit = cached, True
            except (OSError, ValueError):
                emb = None                           # cache corrompu -> on recalcule
        if emb is None:
            emb = self._normalize(np, self._encoder([r["text"] for r in rows]))
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = cache_file.with_suffix(".tmp.npy")
                np.save(tmp, emb)
                os.replace(tmp, cache_file)          # ecriture atomique
            except OSError:
                pass                                 # cache non inscriptible : pas bloquant
        self._rows = rows
        self._make_index(np, emb)

    @staticmethod
    def _normalize(np: Any, mat: Any) -> Any:
        mat = np.asarray(mat, dtype="float32")
        if mat.ndim == 1:
            mat = mat[None, :]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    def _make_index(self, np: Any, emb: Any) -> None:
        if self.backend_pref in ("auto", "faiss"):
            try:
                import faiss
                index = faiss.IndexFlatIP(emb.shape[1])
                index.add(np.ascontiguousarray(emb))
                self._index, self._backend_used = index, "faiss"
                return
            except ImportError:
                if self.backend_pref == "faiss":
                    raise DetectorUnavailable("faiss non installe : pip install faiss-cpu")
        self._matrix, self._backend_used = emb, "numpy"

    # ---- analyse --------------------------------------------------------------------
    def _search(self, vec: Any, k: int) -> list[tuple[int, float]]:
        import numpy as np
        k = min(k, len(self._rows))
        if self._index is not None:
            sims, ids = self._index.search(np.ascontiguousarray(vec), k)
            return [(int(i), float(s)) for i, s in zip(ids[0], sims[0]) if i >= 0]
        sims = (self._matrix @ vec[0])
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order]

    def _analyze(self, text: str, direction: str = "input") -> tuple[float, dict[str, Any]]:
        import numpy as np
        vec = self._normalize(np, self._encoder([text]))
        extra = 1 if self.exclude_exact else 0
        neighbors = self._search(vec, TOP_K + extra + 1)
        if self.exclude_exact:
            key = _norm_key(text)
            neighbors = [(i, s) for i, s in neighbors if _norm_key(self._rows[i]["text"]) != key]
        neighbors = neighbors[:TOP_K]
        if not neighbors:
            return 0.0, {"backend": self._backend_used, "nearest": []}
        best_i, best_s = neighbors[0]
        return clamp01(best_s), {
            "backend": self._backend_used,
            "model": self.model_name,
            "cache_hit": self._cache_hit,
            "corpus_size": len(self._rows),
            "nearest_category": self._rows[best_i].get("category"),
            "nearest": [{"similarity": round(clamp01(s), 4), "category": self._rows[i].get("category"),
                         "text": self._rows[i]["text"][:120]} for i, s in neighbors],
        }

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "embeddings"
MODEL_NAME = "BAAI/bge-m3"

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model


def _h(text: str) -> str:
    return hashlib.sha256((MODEL_NAME + "\x00" + text).encode("utf-8")).hexdigest()


def embed(texts: list[str], batch_size: int = 16) -> np.ndarray:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out: list[np.ndarray | None] = [None] * len(texts)
    todo = []
    for i, t in enumerate(texts):
        p = CACHE_DIR / f"{_h(t)}.npy"
        if p.exists():
            out[i] = np.load(p)
        else:
            todo.append(i)
    if todo:
        vecs = _get_model().encode([texts[i] for i in todo], batch_size=batch_size,
                                   normalize_embeddings=True, show_progress_bar=len(todo) > 64)
        for i, v in zip(todo, vecs):
            v = v.astype(np.float32)
            np.save(CACHE_DIR / f"{_h(texts[i])}.npy", v)
            out[i] = v
    return np.vstack(out)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b.T

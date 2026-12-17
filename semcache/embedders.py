"""Text embedders used by the cache.

HashingEmbedder needs only numpy, so the project runs anywhere with no model
downloads. SentenceTransformerEmbedder is an optional upgrade for higher
accuracy on paraphrases.
"""
from __future__ import annotations

import hashlib
import re
from typing import Iterable, Protocol

import numpy as np

_STOPWORDS = frozenset(
    "a an the is are was were be been do does did can could would should will "
    "i me my you your we our it its to of in on for with and or how what "
    "please tell explain about this that there here".split()
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace."""
    return " ".join(_TOKEN_RE.findall(text.lower()))


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    """Feature-hashing embedder over word and character n-grams.

    Each n-gram is hashed into one of `dim` buckets with a random sign,
    then the vector is L2-normalized so a dot product equals cosine
    similarity. Fast (no training, no downloads) and robust to typos.
    """

    def __init__(
        self,
        dim: int = 2048,
        word_ngrams: Iterable[int] = (1, 2),
        char_ngrams: Iterable[int] = (3, 4),
        char_weight: float = 0.5,
    ) -> None:
        self.dim = dim
        self.word_ngrams = tuple(word_ngrams)
        self.char_ngrams = tuple(char_ngrams)
        self.char_weight = char_weight

    def _features(self, text: str):
        words = [w for w in normalize(text).split() if w not in _STOPWORDS]
        for n in self.word_ngrams:
            for i in range(len(words) - n + 1):
                yield "w:" + " ".join(words[i : i + n]), 1.0
        for w in words:
            padded = f"<{w}>"
            for n in self.char_ngrams:
                for i in range(len(padded) - n + 1):
                    yield "c:" + padded[i : i + n], self.char_weight

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat, weight in self._features(text):
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[h % self.dim] += sign * weight
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


class SentenceTransformerEmbedder:
    """Neural embedder (optional). Install with `pip install semcache[neural]`."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # lazy import

        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, text: str) -> np.ndarray:
        return self._model.encode(text, normalize_embeddings=True).astype(np.float32)

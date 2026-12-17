"""SemanticCache: reuse LLM responses for prompts that mean the same thing."""
from __future__ import annotations

import functools
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .embedders import Embedder, HashingEmbedder, normalize


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token for English)."""
    return max(1, len(text) // 4)


@dataclass
class CacheStats:
    hits: int = 0
    exact_hits: int = 0
    misses: int = 0
    tokens_saved: int = 0
    seconds_saved: float = 0.0
    evictions: int = 0

    @property
    def requests(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.requests if self.requests else 0.0

    def cost_saved(self, usd_per_1k_tokens: float) -> float:
        return self.tokens_saved / 1000 * usd_per_1k_tokens

    def __str__(self) -> str:
        return (
            f"requests={self.requests} hits={self.hits} (exact={self.exact_hits}) "
            f"misses={self.misses} hit_rate={self.hit_rate:.1%} "
            f"tokens_saved={self.tokens_saved} seconds_saved={self.seconds_saved:.2f}"
        )


@dataclass
class Entry:
    prompt: str
    response: str
    tokens: int
    latency: float
    created: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    hits: int = 0


@dataclass
class Match:
    response: str
    similarity: float
    matched_prompt: str
    exact: bool


class SemanticCache:
    """In-memory semantic cache with LRU eviction and optional TTL.

    Args:
        embedder: object with `.embed(text) -> unit vector`. Defaults to HashingEmbedder.
        threshold: minimum cosine similarity to count as a hit (0 to 1).
        max_entries: LRU capacity.
        ttl: seconds before an entry expires (None means never).
    """

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        threshold: float = 0.60,
        max_entries: int = 10_000,
        ttl: Optional[float] = None,
    ) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.embedder = embedder or HashingEmbedder()
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl = ttl
        self.stats = CacheStats()
        self._entries: list[Entry] = []
        self._vectors = np.empty((0, self.embedder.dim), dtype=np.float32)
        self._exact: dict[str, int] = {}
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self._entries)

    # ---- core API -------------------------------------------------------
    def lookup(self, prompt: str) -> Optional[Match]:
        """Return the best cached match for `prompt`, or None. Updates stats."""
        with self._lock:
            self._expire()
            key = normalize(prompt)
            idx, sim, exact = self._exact.get(key), 1.0, True
            if idx is None:
                exact = False
                if not self._entries:
                    self.stats.misses += 1
                    return None
                sims = self._vectors @ self.embedder.embed(prompt)
                idx = int(np.argmax(sims))
                sim = float(sims[idx])
                if sim < self.threshold:
                    self.stats.misses += 1
                    return None
            entry = self._entries[idx]
            entry.hits += 1
            entry.last_used = time.time()
            self.stats.hits += 1
            self.stats.exact_hits += exact
            self.stats.tokens_saved += entry.tokens
            self.stats.seconds_saved += entry.latency
            return Match(entry.response, sim, entry.prompt, exact)

    def store(self, prompt: str, response: str, latency: float = 0.0) -> None:
        """Add a prompt/response pair, evicting the least recently used entry if full."""
        with self._lock:
            if len(self._entries) >= self.max_entries:
                lru = min(range(len(self._entries)), key=lambda i: self._entries[i].last_used)
                self._remove([lru])
                self.stats.evictions += 1
            tokens = estimate_tokens(prompt) + estimate_tokens(response)
            self._entries.append(Entry(prompt, response, tokens, latency))
            self._vectors = np.vstack([self._vectors, self.embedder.embed(prompt)[None, :]])
            self._exact[normalize(prompt)] = len(self._entries) - 1

    def get_or_call(self, prompt: str, fn: Callable[[str], str]) -> str:
        """Return a cached response, or call `fn(prompt)` and cache the result."""
        match = self.lookup(prompt)
        if match is not None:
            return match.response
        start = time.perf_counter()
        response = fn(prompt)
        self.store(prompt, response, latency=time.perf_counter() - start)
        return response

    def wrap(self, fn: Callable[[str], str]) -> Callable[[str], str]:
        """Decorator form: `@cache.wrap` on any `prompt -> response` function."""

        @functools.wraps(fn)
        def wrapper(prompt: str) -> str:
            return self.get_or_call(prompt, fn)

        wrapper.cache = self  # type: ignore[attr-defined]
        return wrapper

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._exact.clear()
            self._vectors = np.empty((0, self.embedder.dim), dtype=np.float32)

    # ---- persistence ----------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Save entries to a JSON file (vectors are recomputed on load)."""
        with self._lock:
            data = {"threshold": self.threshold, "entries": [asdict(e) for e in self._entries]}
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path, embedder: Optional[Embedder] = None, **kwargs) -> "SemanticCache":
        data = json.loads(Path(path).read_text())
        kwargs.setdefault("threshold", data["threshold"])
        cache = cls(embedder=embedder, **kwargs)
        for e in data["entries"]:
            cache.store(e["prompt"], e["response"], e["latency"])
        return cache

    # ---- internals ------------------------------------------------------
    def _expire(self) -> None:
        if self.ttl is None:
            return
        cutoff = time.time() - self.ttl
        old = [i for i, e in enumerate(self._entries) if e.created < cutoff]
        if old:
            self._remove(old)

    def _remove(self, indices: list[int]) -> None:
        drop = set(indices)
        keep = [i for i in range(len(self._entries)) if i not in drop]
        self._entries = [self._entries[i] for i in keep]
        self._vectors = self._vectors[keep]
        self._exact = {normalize(e.prompt): i for i, e in enumerate(self._entries)}

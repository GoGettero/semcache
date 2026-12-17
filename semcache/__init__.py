"""semcache: a semantic cache that cuts LLM API cost and latency."""
from .cache import CacheStats, Match, SemanticCache, estimate_tokens
from .embedders import HashingEmbedder, SentenceTransformerEmbedder, normalize

__all__ = [
    "SemanticCache", "CacheStats", "Match", "estimate_tokens",
    "HashingEmbedder", "SentenceTransformerEmbedder", "normalize",
]
__version__ = "0.1.0"

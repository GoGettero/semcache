import time

import numpy as np
import pytest

from semcache import HashingEmbedder, SemanticCache, normalize


def fake_llm(calls):
    def llm(prompt: str) -> str:
        calls.append(prompt)
        return f"answer to: {prompt}"
    return llm


def test_normalize():
    assert normalize("  Hello,   WORLD!! ") == "hello world"


def test_embedder_is_unit_length_and_deterministic():
    e = HashingEmbedder()
    a, b = e.embed("reset my password"), e.embed("reset my password")
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a), 1.0, atol=1e-5)


def test_paraphrase_more_similar_than_unrelated():
    e = HashingEmbedder()
    q = e.embed("How do I reset my password?")
    para = e.embed("how to reset password")
    other = e.embed("What payment methods do you accept?")
    assert q @ para > q @ other + 0.3


def test_exact_hit_ignores_case_and_punctuation():
    calls = []
    cache = SemanticCache()
    llm = cache.wrap(fake_llm(calls))
    llm("What is Big O notation?")
    llm("what is big o notation")
    assert len(calls) == 1
    assert cache.stats.exact_hits == 1


def test_semantic_hit():
    calls = []
    cache = SemanticCache(threshold=0.5)
    llm = cache.wrap(fake_llm(calls))
    first = llm("How do I reset my password?")
    second = llm("how to reset password")
    assert first == second and len(calls) == 1
    assert cache.stats.hits == 1 and cache.stats.tokens_saved > 0


def test_unrelated_prompt_misses():
    calls = []
    cache = SemanticCache()
    llm = cache.wrap(fake_llm(calls))
    llm("How do I reset my password?")
    llm("Do you ship internationally?")
    assert len(calls) == 2


def test_lru_eviction():
    cache = SemanticCache(max_entries=2)
    cache.store("alpha question", "a")
    cache.store("beta question", "b")
    cache.lookup("alpha question")  # alpha becomes most recently used
    cache.store("gamma question", "c")
    assert len(cache) == 2 and cache.stats.evictions == 1
    assert cache.lookup("beta question") is None
    assert cache.lookup("alpha question").response == "a"


def test_ttl_expiry():
    cache = SemanticCache(ttl=0.05)
    cache.store("temporary prompt", "x")
    time.sleep(0.1)
    assert cache.lookup("temporary prompt") is None
    assert len(cache) == 0


def test_save_and_load(tmp_path):
    cache = SemanticCache(threshold=0.7)
    cache.store("explain recursion", "a function calling itself", latency=1.2)
    path = tmp_path / "cache.json"
    cache.save(path)
    loaded = SemanticCache.load(path)
    assert loaded.threshold == 0.7
    assert loaded.lookup("Explain recursion!").response == "a function calling itself"


def test_invalid_threshold():
    with pytest.raises(ValueError):
        SemanticCache(threshold=0)

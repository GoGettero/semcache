"""Minimal usage example. Swap `call_llm` for a real API call (OpenAI, Anthropic, etc.)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semcache import SemanticCache  # noqa: E402

cache = SemanticCache(threshold=0.6)


@cache.wrap
def call_llm(prompt: str) -> str:
    time.sleep(0.5)  # pretend this is a slow, paid API call
    return f"(model answer for: {prompt})"


for q in [
    "How do I reset my password?",
    "how to reset password",          # paraphrase -> served from cache
    "What is your refund policy?",
    "refund policy details",         # paraphrase -> served from cache
    "What is your refund policy?",    # exact repeat -> served from cache
]:
    t0 = time.perf_counter()
    answer = call_llm(q)
    print(f"{(time.perf_counter() - t0) * 1000:7.1f} ms  {q!r}")

print("\n" + str(cache.stats))

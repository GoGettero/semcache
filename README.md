# semcache

**A lightweight semantic cache that cuts LLM API cost and latency.**

Apps built on large language models get the same question asked many different ways.
"How do I reset my password?" and "how to reset password" mean the same thing, but a
normal cache treats them as different keys and pays for two API calls.

`semcache` embeds each prompt as a vector and serves a cached answer when a new prompt
is close enough in meaning to one it has seen before.

## Results

Benchmark on a 108-request customer-support workload (15 intents, paraphrased queries,
some intents deliberately similar, like *reset password* vs *change password*):

| Threshold | Hit rate | False hits | Cost saved | Latency saved |
|---:|---:|---:|---:|---:|
| 0.30 | 81.5% | 17.0% | 81.5% | 81.5% |
| **0.40** | **75.9%** | **0.0%** | **75.8%** | **75.9%** |
| 0.60 | 66.7% | 0.0% | 66.6% | 66.7% |
| 0.80 | 55.6% | 0.0% | 55.5% | 55.6% |
| 1.00 (exact match only) | 51.9% | 0.0% | 51.8% | 51.9% |

- Semantic matching gets **46% more cache hits** than exact-match caching (75.9% vs 51.9%) with zero wrong answers.
- Lookups take about **0.03 ms**, versus hundreds of ms for a real API call.
- Pushing the threshold too low starts returning wrong answers, so the benchmark sweeps it to find the best safe value.

Reproduce it with `python benchmarks/run_benchmark.py`.

## Built with

- **Python 3.9+**: the whole library, benchmark and tests
- **NumPy**: vector math for embeddings and similarity search
- **pytest**: automated tests
- **GitHub Actions** (YAML): runs the tests on every push
- **sentence-transformers** (optional): neural embeddings for better paraphrase matching

## Features

- Drop-in decorator for any `prompt -> response` function (OpenAI, Anthropic, local models)
- Exact-match fast path plus cosine-similarity semantic matching
- LRU eviction and optional TTL expiry
- Thread-safe
- Save to and load from disk
- Built-in stats: hit rate, tokens saved, seconds saved, cost saved
- **No model downloads needed.** The default embedder uses feature hashing over word and
  character n-grams (numpy only). Optional neural embeddings via `sentence-transformers`.

## Install

```bash
git clone https://github.com/GoGettero/semcache.git
cd semcache
pip install -e ".[dev]"          # add ,neural for sentence-transformers
```

## Usage

```python
from semcache import SemanticCache

cache = SemanticCache(threshold=0.6)

@cache.wrap
def ask(prompt: str) -> str:
    return my_llm_client.complete(prompt)   # any real API call

ask("How do I reset my password?")   # calls the API
ask("how to reset password")         # served from cache, ~0.1 ms

print(cache.stats)
print(f"${cache.stats.cost_saved(usd_per_1k_tokens=0.01):.4f} saved")
```

Run the demo: `python examples/quickstart.py`

## How it works

1. **Normalize** the prompt (lowercase, strip punctuation). If it matches a cached prompt exactly, return immediately.
2. **Embed** the prompt. `HashingEmbedder` drops stopwords, extracts word 1 and 2-grams plus
   character 3 and 4-grams, hashes each into a 2048-dim vector with a random sign, and L2-normalizes it.
   Character n-grams make it tolerant of typos and word forms ("refund" vs "refunds").
3. **Search** with one matrix-vector product over all cached vectors (cosine similarity).
4. If the best similarity is at or above `threshold`, return that response. Otherwise call the model and store the result.

## Project layout

```
semcache/
  cache.py          SemanticCache, stats, eviction, persistence
  embedders.py      HashingEmbedder and SentenceTransformerEmbedder
benchmarks/
  dataset.py        synthetic workload with paraphrase groups
  run_benchmark.py  threshold sweep: hit rate vs false hits vs savings
examples/
  quickstart.py
tests/
  test_cache.py
```

## Roadmap

- Approximate nearest neighbor index (FAISS) for very large caches
- Redis backend for sharing a cache across servers
- Per-user or per-context cache namespaces
- Benchmark on a real public dataset (e.g. Quora Question Pairs)

## License

MIT

"""Benchmark semcache against a simulated LLM and sweep the similarity threshold.

Run:  python benchmarks/run_benchmark.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import workload  # noqa: E402
from semcache import SemanticCache, estimate_tokens  # noqa: E402

USD_PER_1K_TOKENS = 0.01   # blended input/output price, adjust for your model
LLM_LATENCY_S = 0.8        # simulated round-trip time for a real API call
ANSWER = "x" * 1200        # simulated ~300-token answer


def run(threshold: float, items, embedder=None):
    cache = SemanticCache(embedder=embedder, threshold=threshold)
    intent_of: dict[str, str] = {}
    correct = wrong = 0
    lookup_time = 0.0
    for prompt, intent in items:
        t0 = time.perf_counter()
        match = cache.lookup(prompt)
        lookup_time += time.perf_counter() - t0
        if match is None:
            cache.store(prompt, ANSWER, latency=LLM_LATENCY_S)
            intent_of[prompt] = intent
        elif intent_of[match.matched_prompt] == intent:
            correct += 1
        else:
            wrong += 1
    n = len(items)
    baseline_tokens = sum(estimate_tokens(p) + estimate_tokens(ANSWER) for p, _ in items)
    s = cache.stats
    return {
        "threshold": threshold,
        "hit_rate": s.hit_rate,
        "false_hit_rate": wrong / max(1, correct + wrong),
        "cost_saved_pct": s.tokens_saved / baseline_tokens,
        "latency_saved_pct": s.seconds_saved / (n * LLM_LATENCY_S),
        "avg_lookup_ms": lookup_time / n * 1000,
        "cost_saved_usd": s.cost_saved(USD_PER_1K_TOKENS),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural", action="store_true", help="use sentence-transformers embedder")
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()

    embedder = None
    if args.neural:
        from semcache import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()

    items = workload(repeats=args.repeats)
    print(f"Workload: {len(items)} requests\n")
    print(f"{'threshold':>9} | {'hit rate':>8} | {'false hits':>10} | {'cost saved':>10} | "
          f"{'latency saved':>13} | {'lookup ms':>9}")
    print("-" * 75)
    results = [run(t, items, embedder) for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]
    for r in results:
        print(f"{r['threshold']:>9.2f} | {r['hit_rate']:>8.1%} | {r['false_hit_rate']:>10.1%} | "
              f"{r['cost_saved_pct']:>10.1%} | {r['latency_saved_pct']:>13.1%} | "
              f"{r['avg_lookup_ms']:>9.3f}")

    safe = [r for r in results if r["false_hit_rate"] <= 0.02]
    best = max(safe, key=lambda r: r["hit_rate"]) if safe else results[-1]
    exact = results[-1]
    print(f"\nBest threshold with <=2% false hits: {best['threshold']:.2f} "
          f"(hit rate {best['hit_rate']:.1%} vs {exact['hit_rate']:.1%} for exact-match caching)")


if __name__ == "__main__":
    main()

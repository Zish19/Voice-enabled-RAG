import asyncio
import os
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
QUERIES_PATH = REPO_ROOT / "data" / "processed" / "latency_queries.parquet"


async def run_benchmarks(url: str, limit: int = 200) -> None:
    print(f"Loading latency queries from {QUERIES_PATH}...")
    queries_df = pl.read_parquet(QUERIES_PATH)
    queries = queries_df["query"].to_list()[:limit]

    timings_embed: list[float] = []
    timings_retrieve: list[float] = []
    timings_generate: list[float] = []
    timings_total: list[float] = []
    errors = 0
    refusals = 0

    async with httpx.AsyncClient(timeout=30.0) as client:
        print(f"Target URL: {url}")
        print("Running warm-up...")
        for _ in range(3):
            try:
                await client.post(url, json={"query_text": "hello world"})
            except httpx.HTTPError:
                pass

        print(f"Running {len(queries)} benchmark queries...")
        for i, query in enumerate(queries):
            if i % 20 == 0:
                print(f"Query {i}/{len(queries)}")

            t0 = time.perf_counter()
            try:
                resp = await client.post(url, json={"query_text": query})
            except httpx.HTTPError:
                errors += 1
                continue

            total_ms = (time.perf_counter() - t0) * 1000
            if resp.status_code != 200:
                errors += 1
                continue

            data = resp.json()
            if data.get("refused"):
                refusals += 1
            elif data.get("error"):
                errors += 1
                continue

            t = data.get("timings", {})
            if "embed" in t:
                timings_embed.append(float(t["embed"]))
            if "retrieve" in t:
                timings_retrieve.append(float(t["retrieve"]))
            if "generate" in t:
                timings_generate.append(float(t["generate"]))
            timings_total.append(total_ms)

    def print_percentiles(name: str, values: list[float]) -> None:
        if not values:
            return
        p50 = np.percentile(values, 50)
        p70 = np.percentile(values, 70)
        p95 = np.percentile(values, 95)
        p99 = np.percentile(values, 99)
        p100 = np.max(values)
        print(f"| {name} | {p50:.2f}ms | {p70:.2f}ms | {p95:.2f}ms | {p99:.2f}ms | {p100:.2f}ms |")

    print("\n## Latency Benchmark Results")
    print(f"Queries: {len(queries)}, Errors: {errors}, Refusals: {refusals}")
    print("| Stage | P50 | P70 | P95 | P99 | P100 |")
    print("|---|---|---|---|---|---|")
    print_percentiles("Query Embedding", timings_embed)
    print_percentiles("Vector Search", timings_retrieve)
    print_percentiles("LLM Generation (Groq)", timings_generate)
    print_percentiles("Total Hot Path", timings_total)


if __name__ == "__main__":
    default_url = os.environ.get("RAG_API_URL", "http://localhost:3000/api/rag")
    target = sys.argv[1] if len(sys.argv) > 1 else default_url
    asyncio.run(run_benchmarks(target))

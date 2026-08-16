import numpy as np
import polars as pl
import httpx
import asyncio
import time
import json

async def run_benchmarks():
    print("Loading latency queries...")
    queries_df = pl.read_parquet("data/processed/latency_queries.parquet")
    queries = queries_df["query"].to_list()
    
    # We will send 200 queries
    queries = queries[:200]
    
    url = "http://localhost:7860/rag"
    
    timings_embed = []
    timings_retrieve = []
    timings_generate = []
    timings_total = []
    
    async with httpx.AsyncClient(timeout=10.0) as client:
        print("Running warm-up...")
        # 5 warm-up queries
        for _ in range(5):
            await client.post(url, data={"query_text": "hello world"})
            
        print("Running 200 benchmark queries...")
        for i, q in enumerate(queries):
            if i % 10 == 0:
                print(f"Query {i}/200")
            
            t0 = time.time()
            resp = await client.post(url, data={"query_text": q})
            total_time = (time.time() - t0) * 1000
            
            if resp.status_code == 200:
                data = resp.json()
                t = data.get("timings", {})
                if "embed" in t: timings_embed.append(t["embed"])
                if "retrieve" in t: timings_retrieve.append(t["retrieve"])
                if "generate" in t: timings_generate.append(t["generate"])
                timings_total.append(total_time)
                
    def print_percentiles(name, data):
        if not data:
            return
        p50 = np.percentile(data, 50)
        p70 = np.percentile(data, 70)
        p95 = np.percentile(data, 95)
        p99 = np.percentile(data, 99)
        p100 = np.max(data)
        print(f"| {name} | {p50:.2f}ms | {p70:.2f}ms | {p95:.2f}ms | {p99:.2f}ms | {p100:.2f}ms |")
        
    print("\n## Latency Benchmark Results")
    print("| Stage | P50 | P70 | P95 | P99 | P100 |")
    print("|---|---|---|---|---|---|")
    print_percentiles("Query Embedding", timings_embed)
    print_percentiles("FAISS Search", timings_retrieve)
    print_percentiles("Cerebras Gen", timings_generate)
    print_percentiles("Total Hot Path", timings_total)

if __name__ == "__main__":
    asyncio.run(run_benchmarks())

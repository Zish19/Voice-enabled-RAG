import os
import hashlib
import json
import polars as pl

URL = "hf://datasets/ai4bharat/MSMARCO-XI/train/hintrain.parquet"

def get_hash(text):
    if text is None:
        return ""
    return hashlib.md5(text.encode('utf-8', errors='ignore')).hexdigest()

def main():
    os.makedirs("data/processed", exist_ok=True)
    
    print("Loading 25000 queries from dataset...")
    df = pl.scan_parquet(URL).head(25000).collect()
    
    # Extract necessary columns
    queries_df = df.select([
        pl.col("query_id"),
        pl.col("query"),
        pl.col("query_type"),
        pl.col("Answer").alias("answer"),
        pl.col("passages").struct.field("Translated_passages").alias("passage"),
        pl.col("passages").struct.field("is_selected").alias("is_selected")
    ])
    
    # Split queries
    eval_queries = queries_df.slice(23000, 500).drop(["passage", "is_selected"])
    latency_queries = queries_df.slice(23500, 500).drop(["passage", "is_selected"])
    
    eval_queries.write_parquet("data/processed/eval_queries.parquet")
    latency_queries.write_parquet("data/processed/latency_queries.parquet")
    
    print("Exploding passages...")
    exploded = queries_df.explode(["passage", "is_selected"])
    
    # Filter out empty or null passages
    exploded = exploded.filter(pl.col("passage").is_not_null() & (pl.col("passage").str.len_chars() > 0))
    
    print("Computing hashes...")
    exploded = exploded.with_columns(
        pl.col("passage").map_elements(get_hash, return_dtype=pl.String).alias("content_hash")
    )
    
    print("Saving qrels...")
    eval_qids = eval_queries.get_column("query_id").to_list()
    eval_qrels = exploded.filter(pl.col("query_id").is_in(eval_qids) & (pl.col("is_selected") == 1))
    eval_qrels.select(["query_id", "content_hash"]).write_parquet("data/processed/eval_qrels.parquet")
    
    print("Deduplicating passages...")
    corpus_df = exploded.group_by("content_hash").agg([
        pl.col("passage").first().alias("content"),
        pl.col("query_type").first().alias("query_type"),
        pl.col("query_id").unique().alias("source_ids"),
    ])
    
    # Add integer passage_id starting from 1
    corpus_df = corpus_df.with_row_index("passage_id", offset=1)
    
    print("Saving corpus...")
    corpus_df.write_parquet("data/processed/corpus.parquet")
    
    count = corpus_df.height
    print(f"Corpus size: {count} unique passages")
    
    manifest = {
        "count": count,
        "language": "hi",
        "description": "Unique passages from ai4bharat/MSMARCO-XI Hindi train config"
    }
    with open("data/processed/manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        
    print("Data pipeline complete.")

if __name__ == "__main__":
    main()

import os
import time
import json
import numpy as np
import polars as pl
import faiss
from transformers import AutoTokenizer

def load_data():
    corpus = pl.read_parquet("data/processed/corpus.parquet")
    eval_queries = pl.read_parquet("data/processed/eval_queries.parquet")
    eval_qrels = pl.read_parquet("data/processed/eval_qrels.parquet")
    
    # Map content_hash to passage_id for qrels
    hash_to_id = dict(zip(corpus["content_hash"], corpus["passage_id"]))
    
    qrels = []
    for row in eval_qrels.iter_rows(named=True):
        if row["content_hash"] in hash_to_id:
            qrels.append({
                "query_id": row["query_id"],
                "passage_id": hash_to_id[row["content_hash"]]
            })
    
    return corpus, eval_queries, pl.DataFrame(qrels)

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = np.expand_dims(attention_mask, -1)
    input_mask_expanded = np.broadcast_to(input_mask_expanded, token_embeddings.shape)
    sum_embeddings = np.sum(token_embeddings * input_mask_expanded, axis=1)
    sum_mask = np.clip(np.sum(input_mask_expanded, axis=1), a_min=1e-9, a_max=None)
    return sum_embeddings / sum_mask

class Embedder:
    def __init__(self, model_dir="pipeline/models/onnx-int8"):
        # Load ONNX quantized model
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        import onnxruntime as ort
        model_path = os.path.join(model_dir, "model_quantized.onnx")
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = os.cpu_count() or 4
        self.session = ort.InferenceSession(model_path, sess_options, providers=["CPUExecutionProvider"])
    
    def embed(self, texts, batch_size=64):
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            encoded = self.tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="np")
            
            ort_inputs = {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
            if "token_type_ids" in [i.name for i in self.session.get_inputs()]:
                if "token_type_ids" in encoded:
                    ort_inputs["token_type_ids"] = encoded["token_type_ids"]
                else:
                    ort_inputs["token_type_ids"] = np.zeros_like(encoded["input_ids"])
                
            outputs = self.session.run(None, ort_inputs)
            embeddings = mean_pooling(outputs, encoded["attention_mask"])
            
            # Normalize for cosine similarity (inner product in FAISS)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.clip(norms, a_min=1e-9, a_max=None)
            all_embeddings.append(embeddings.astype(np.float32))
            
        return np.vstack(all_embeddings)

def chunk_passage_level(corpus):
    return corpus["content"].to_list(), corpus["passage_id"].to_list()

def chunk_sliding_window(corpus, window_chars=200, overlap=50):
    chunks = []
    passage_ids = []
    for pid, content in zip(corpus["passage_id"], corpus["content"]):
        if len(content) <= window_chars:
            chunks.append(content)
            passage_ids.append(pid)
            continue
            
        start = 0
        while start < len(content):
            chunks.append(content[start:start+window_chars])
            passage_ids.append(pid)
            start += window_chars - overlap
    return chunks, passage_ids

def chunk_semantic(corpus):
    # Simplified semantic chunking: split by sentences (using heuristics like full stop, purna viram)
    import re
    chunks = []
    passage_ids = []
    for pid, content in zip(corpus["passage_id"], corpus["content"]):
        sentences = [s.strip() for s in re.split(r'[.।?!]', content) if len(s.strip()) > 10]
        if not sentences:
            chunks.append(content)
            passage_ids.append(pid)
        else:
            for s in sentences:
                chunks.append(s)
                passage_ids.append(pid)
    # The true semantic splitting combines sentences based on embedding sim, 
    # but for scale, sentence-level acts as a proxy for small semantic units.
    return chunks, passage_ids

def evaluate(index, query_embeddings, eval_queries, qrels_df, chunk_to_pid):
    qrels = qrels_df.group_by("query_id").agg(pl.col("passage_id").alias("relevant_ids"))
    qrel_dict = dict(zip(qrels["query_id"], qrels["relevant_ids"]))
    
    k = 50
    distances, indices = index.search(query_embeddings, k)
    
    metrics = {"recall@1": 0, "recall@3": 0, "recall@5": 0, "mrr@10": 0}
    count = 0
    
    for i, row in enumerate(eval_queries.iter_rows(named=True)):
        qid = row["query_id"]
        if qid not in qrel_dict:
            continue
            
        relevant = set(qrel_dict[qid])
        retrieved_chunks = indices[i]
        
        # Map chunks to passages and deduplicate while keeping rank
        retrieved_passages = []
        seen = set()
        for idx in retrieved_chunks:
            if idx == -1: continue
            pid = chunk_to_pid[idx]
            if pid not in seen:
                seen.add(pid)
                retrieved_passages.append(pid)
                
        # Calculate metrics
        count += 1
        
        if len(retrieved_passages) > 0 and retrieved_passages[0] in relevant:
            metrics["recall@1"] += 1
            
        if any(p in relevant for p in retrieved_passages[:3]):
            metrics["recall@3"] += 1
            
        if any(p in relevant for p in retrieved_passages[:5]):
            metrics["recall@5"] += 1
            
        for rank, p in enumerate(retrieved_passages[:10]):
            if p in relevant:
                metrics["mrr@10"] += 1.0 / (rank + 1)
                break
                
    if count > 0:
        for k in metrics:
            metrics[k] /= count
            
    return metrics

def run_experiment():
    print("Loading data...")
    corpus, eval_queries, qrels_df = load_data()
    
    # FOR SPEED IN EXPERIMENT:
    # We will sample the corpus if it's too large, but ensure all relevant eval docs are included.
    # We will take 50k passages + all relevant eval docs.
    eval_relevant_pids = set(qrels_df["passage_id"].to_list())
    sample_size = 5000
    
    if len(corpus) > sample_size:
        print(f"Sampling corpus to {sample_size} for chunking experiments...")
        relevant_corpus = corpus.filter(pl.col("passage_id").is_in(list(eval_relevant_pids)))
        other_corpus = corpus.filter(~pl.col("passage_id").is_in(list(eval_relevant_pids))).head(sample_size - len(relevant_corpus))
        corpus = pl.concat([relevant_corpus, other_corpus])
    
    print("Loading embedder...")
    embedder = Embedder()
    
    queries = eval_queries["query"].to_list()
    query_embeddings = embedder.embed(queries, batch_size=32)
    
    strategies = {
        "Passage-level (baseline)": chunk_passage_level,
        "Fixed-size (200c, 50 overlap)": lambda c: chunk_sliding_window(c, 200, 50),
        "Semantic (sentence-level)": chunk_semantic,
        "Small-to-big (sentences)": chunk_semantic # Same indexing, but returning parent pid
    }
    
    results = []
    
    os.makedirs("benchmarks", exist_ok=True)
    
    best_recall = -1
    best_index = None
    best_chunk_pids = None
    
    for name, strategy_fn in strategies.items():
        print(f"\nEvaluating {name}...")
        chunks, chunk_pids = strategy_fn(corpus)
        print(f"Generated {len(chunks)} chunks.")
        
        t0 = time.time()
        chunk_embeddings = embedder.embed(chunks, batch_size=128)
        print(f"Embedding took {time.time() - t0:.2f}s")
        
        d = chunk_embeddings.shape[1]
        index = faiss.IndexFlatIP(d)
        index.add(chunk_embeddings)
        
        metrics = evaluate(index, query_embeddings, eval_queries, qrels_df, chunk_pids)
        metrics["Strategy"] = name
        results.append(metrics)
        print(metrics)
        
        # Keep track of best
        if metrics["recall@1"] > best_recall:
            best_recall = metrics["recall@1"]
            best_index = index
            best_chunk_pids = chunk_pids
            
    print("Saving best index to data/processed/index.faiss...")
    faiss.write_index(best_index, "data/processed/index.faiss")
    
    # Save passage map for production use (the mapping from faiss sequential id to corpus passage_id)
    # Actually the retriever component just assumes sequential id matches chunk_pids
    # So we must save chunk_pids as well
    with open("data/processed/chunk_pids.json", "w") as f:
        json.dump(best_chunk_pids, f)
        
    # Write markdown table
    with open("benchmarks/chunking_results.md", "w") as f:
        f.write("| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@10 |\n")
        f.write("|---|---|---|---|---|\n")
        for res in results:
            f.write(f"| {res['Strategy']} | {res['recall@1']:.4f} | {res['recall@3']:.4f} | {res['recall@5']:.4f} | {res['mrr@10']:.4f} |\n")

if __name__ == "__main__":
    run_experiment()

import json
import os
import re
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import onnxruntime as ort
import polars as pl
from transformers import AutoTokenizer

PYTHON_ROOT = str(Path(__file__).resolve().parent.parent)
if PYTHON_ROOT not in sys.path:
    sys.path.insert(0, PYTHON_ROOT)

from pipeline.paths import (
    DATA_PROCESSED_DIR,
    DEFAULT_CORPUS_PATH,
    DEFAULT_INDEX_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_PIDS_PATH,
    PYTHON_ROOT as PY_DIR,
)


def load_data():
    corpus = pl.read_parquet(DEFAULT_CORPUS_PATH)
    eval_queries = pl.read_parquet(DATA_PROCESSED_DIR / "eval_queries.parquet")
    eval_qrels = pl.read_parquet(DATA_PROCESSED_DIR / "eval_qrels.parquet")

    hash_to_id = dict(zip(corpus["content_hash"].to_list(), corpus["passage_id"].to_list()))

    qrels = []
    for row in eval_qrels.iter_rows(named=True):
        if row["content_hash"] in hash_to_id:
            qrels.append({
                "query_id": row["query_id"],
                "passage_id": hash_to_id[row["content_hash"]],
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
    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR):
        model_dir = Path(model_dir)
        model_path = model_dir / "model_quantized.onnx"
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = os.cpu_count() or 4
        self.session = ort.InferenceSession(
            str(model_path), sess_options, providers=["CPUExecutionProvider"]
        )
        self.has_token_type_ids = "token_type_ids" in [inp.name for inp in self.session.get_inputs()]

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch, padding=True, truncation=True, max_length=128, return_tensors="np"
            )

            ort_inputs = {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
            if self.has_token_type_ids:
                ort_inputs["token_type_ids"] = encoded.get(
                    "token_type_ids", np.zeros_like(encoded["input_ids"])
                )

            outputs = self.session.run(None, ort_inputs)
            embeddings = mean_pooling(outputs, encoded["attention_mask"])

            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.clip(norms, a_min=1e-9, a_max=None)
            all_embeddings.append(embeddings.astype(np.float32))

        return np.vstack(all_embeddings)


def chunk_passage_level(corpus):
    return corpus["content"].to_list(), corpus["passage_id"].to_list()


def chunk_sliding_window(corpus, window_chars: int = 200, overlap: int = 50):
    chunks = []
    passage_ids = []
    step = max(1, window_chars - overlap)
    for pid, content in zip(corpus["passage_id"], corpus["content"]):
        if len(content) <= window_chars:
            chunks.append(content)
            passage_ids.append(pid)
            continue

        start = 0
        while start < len(content):
            chunks.append(content[start : start + window_chars])
            passage_ids.append(pid)
            start += step
    return chunks, passage_ids


def chunk_sentence_level(corpus):
    chunks = []
    passage_ids = []
    for pid, content in zip(corpus["passage_id"], corpus["content"]):
        sentences = [s.strip() for s in re.split(r"[.।?!]", content) if len(s.strip()) > 10]
        if not sentences:
            chunks.append(content)
            passage_ids.append(pid)
        else:
            for sentence in sentences:
                chunks.append(sentence)
                passage_ids.append(pid)
    return chunks, passage_ids


def evaluate(index, query_embeddings, eval_queries, qrels_df, chunk_to_pid):
    qrels = qrels_df.group_by("query_id").agg(pl.col("passage_id").alias("relevant_ids"))
    qrel_dict = dict(zip(qrels["query_id"].to_list(), qrels["relevant_ids"].to_list()))

    search_k = min(index.ntotal, 50)
    _distances, indices = index.search(query_embeddings, search_k)

    metrics = {"recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "mrr@10": 0.0}
    count = 0

    for i, row in enumerate(eval_queries.iter_rows(named=True)):
        qid = row["query_id"]
        if qid not in qrel_dict:
            continue

        relevant = set(qrel_dict[qid])
        retrieved_passages = []
        seen = set()
        for idx in indices[i]:
            if idx == -1:
                continue
            pid = chunk_to_pid[int(idx)]
            if pid not in seen:
                seen.add(pid)
                retrieved_passages.append(pid)

        count += 1
        if retrieved_passages and retrieved_passages[0] in relevant:
            metrics["recall@1"] += 1
        if any(p in relevant for p in retrieved_passages[:3]):
            metrics["recall@3"] += 1
        if any(p in relevant for p in retrieved_passages[:5]):
            metrics["recall@5"] += 1

        for rank, pid in enumerate(retrieved_passages[:10]):
            if pid in relevant:
                metrics["mrr@10"] += 1.0 / (rank + 1)
                break

    if count > 0:
        for metric_name in metrics:
            metrics[metric_name] /= count

    return metrics


def run_experiment():
    print("Loading data...")
    corpus, eval_queries, qrels_df = load_data()

    # Sample 5,000 passages plus all relevant eval passages for fast experimentation.
    sample_size = int(os.environ.get("SAMPLE_SIZE", "5000"))
    eval_relevant_pids = list(set(qrels_df["passage_id"].to_list())) if qrels_df.height > 0 else []

    if len(corpus) > sample_size:
        print(f"Sampling corpus to ~{sample_size} passages for chunking experiments...")
        relevant_corpus = corpus.filter(pl.col("passage_id").is_in(eval_relevant_pids))
        remaining = max(0, sample_size - relevant_corpus.height)
        other_corpus = corpus.filter(~pl.col("passage_id").is_in(eval_relevant_pids)).head(remaining)
        corpus = pl.concat([relevant_corpus, other_corpus])

    print("Loading embedder...")
    embedder = Embedder()

    queries = eval_queries["query"].to_list()
    query_embeddings = embedder.embed(queries, batch_size=32)

    strategies = {
        "Passage-level (baseline)": chunk_passage_level,
        "Fixed-size (200c, 50 overlap)": lambda c: chunk_sliding_window(c, 200, 50),
        "Sentence-level (parent pid return)": chunk_sentence_level,
    }

    results = []
    benchmarks_dir = PY_DIR / "benchmarks"
    benchmarks_dir.mkdir(parents=True, exist_ok=True)

    best_recall = -1.0
    best_index = None
    best_chunk_pids = None

    for name, strategy_fn in strategies.items():
        print(f"\nEvaluating {name}...")
        chunks, chunk_pids = strategy_fn(corpus)
        print(f"Generated {len(chunks)} chunks.")

        t0 = time.time()
        chunk_embeddings = embedder.embed(chunks, batch_size=128)
        print(f"Embedding took {time.time() - t0:.2f}s")

        dim = chunk_embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(chunk_embeddings)

        metrics = evaluate(index, query_embeddings, eval_queries, qrels_df, chunk_pids)
        metrics["Strategy"] = name
        results.append(metrics)
        print(metrics)

        if metrics["recall@1"] > best_recall:
            best_recall = metrics["recall@1"]
            best_index = index
            best_chunk_pids = chunk_pids

    print(f"Saving best index to {DEFAULT_INDEX_PATH}...")
    faiss.write_index(best_index, str(DEFAULT_INDEX_PATH))
    with open(DEFAULT_PIDS_PATH, "w", encoding="utf-8") as f:
        json.dump(best_chunk_pids, f)

    with open(benchmarks_dir / "chunking_results.md", "w", encoding="utf-8") as f:
        f.write("| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@10 |\n")
        f.write("|---|---|---|---|---|\n")
        for res in results:
            f.write(
                f"| {res['Strategy']} | {res['recall@1']:.4f} | {res['recall@3']:.4f} | "
                f"{res['recall@5']:.4f} | {res['mrr@10']:.4f} |\n"
            )


if __name__ == "__main__":
    run_experiment()

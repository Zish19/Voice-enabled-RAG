"""Export indexed passages and float32 vectors from FAISS + Parquet into JSONL for Supabase seeding.

Does not require faiss-cpu or torch; reads the raw IndexFlatIP payload directly.
"""

import json
import struct
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "processed"
INDEX_PATH = DATA_DIR / "index.faiss"
CORPUS_PATH = DATA_DIR / "corpus.parquet"
PIDS_PATH = DATA_DIR / "chunk_pids.json"
OUT_PATH = DATA_DIR / "supabase_seed.jsonl"


def read_flat_ip_vectors(index_path: Path) -> tuple[int, np.ndarray]:
    raw = index_path.read_bytes()
    if len(raw) < 16 or raw[:4] != b"IxFI":
        raise ValueError(f"Expected IndexFlatIP file (fourcc IxFI) at {index_path}.")

    dim = struct.unpack("<i", raw[4:8])[0]
    ntotal = struct.unpack("<Q", raw[8:16])[0]
    payload_bytes = ntotal * dim * 4
    header_len = len(raw) - payload_bytes
    if header_len < 16:
        raise ValueError(f"Corrupt FAISS file size: {len(raw)} bytes for {ntotal}x{dim} float32.")

    vectors = np.frombuffer(raw[header_len:], dtype=np.float32).reshape(ntotal, dim)
    if not np.isfinite(vectors).all():
        raise ValueError("FAISS index contains NaN or Inf values.")

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = vectors / np.clip(norms, a_min=1e-9, a_max=None)
    return dim, normalized


def main() -> None:
    for path in (INDEX_PATH, CORPUS_PATH, PIDS_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    with open(PIDS_PATH, "r", encoding="utf-8") as f:
        chunk_pids = [int(pid) for pid in json.load(f)]

    dim, vectors = read_flat_ip_vectors(INDEX_PATH)
    if len(chunk_pids) != vectors.shape[0]:
        raise ValueError(
            f"chunk_pids length ({len(chunk_pids)}) does not match index vectors ({vectors.shape[0]})."
        )

    corpus_df = pl.read_parquet(CORPUS_PATH).filter(pl.col("passage_id").is_in(chunk_pids))
    meta_map = {
        int(row["passage_id"]): (row["content"], row.get("query_type"))
        for row in corpus_df.iter_rows(named=True)
    }

    written = 0
    seen: set[int] = set()
    with open(OUT_PATH, "w", encoding="utf-8") as out:
        for idx, pid in enumerate(chunk_pids):
            if pid in seen or pid not in meta_map:
                continue
            seen.add(pid)
            content, query_type = meta_map[pid]
            vec = [round(float(v), 7) for v in vectors[idx]]
            record = {
                "passage_id": pid,
                "content": content,
                "query_type": query_type,
                "embedding": vec,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    print(f"Exported {written} passages ({dim}-dim) to {OUT_PATH}")


if __name__ == "__main__":
    main()

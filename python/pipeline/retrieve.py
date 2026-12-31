import asyncio
import json
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import polars as pl

from harness.error import ErrorType, RAGException
from harness.schemas import Passage, RetrieveRequest, RetrieveResponse
from pipeline.paths import DEFAULT_CORPUS_PATH, DEFAULT_INDEX_PATH, DEFAULT_PIDS_PATH


class RetrieverComponent:
    def __init__(
        self,
        index_path: Optional[str | Path] = None,
        corpus_path: Optional[str | Path] = None,
        pids_path: Optional[str | Path] = None,
    ):
        resolved_index = Path(index_path) if index_path is not None else DEFAULT_INDEX_PATH
        resolved_corpus = Path(corpus_path) if corpus_path is not None else DEFAULT_CORPUS_PATH
        resolved_pids = Path(pids_path) if pids_path is not None else DEFAULT_PIDS_PATH

        for label, path in (
            ("FAISS index", resolved_index),
            ("corpus parquet", resolved_corpus),
            ("chunk_pids JSON", resolved_pids),
        ):
            if not path.exists():
                raise RAGException(ErrorType.CONFIG_ERROR, f"Missing {label}: {path}")

        self.index = faiss.read_index(str(resolved_index))
        corpus_df = pl.read_parquet(str(resolved_corpus))
        self.passage_map = dict(zip(corpus_df["passage_id"].to_list(), corpus_df["content"].to_list()))
        with open(resolved_pids, "r", encoding="utf-8") as f:
            self.chunk_pids = json.load(f)

        if self.index.ntotal != len(self.chunk_pids):
            raise RAGException(
                ErrorType.CONFIG_ERROR,
                f"Index size ({self.index.ntotal}) does not match chunk_pids length ({len(self.chunk_pids)}).",
            )

    def _search_sync(self, query_embedding: list[float], top_k: int) -> list[Passage]:
        if len(query_embedding) != self.index.d:
            raise RAGException(
                ErrorType.RETRIEVAL_EMPTY,
                f"Embedding dimension mismatch: expected {self.index.d}, got {len(query_embedding)}.",
            )

        query_emb = np.array([query_embedding], dtype=np.float32)
        if not np.isfinite(query_emb).all():
            raise RAGException(ErrorType.RETRIEVAL_EMPTY, "Query embedding contains non-finite values.")

        search_k = min(self.index.ntotal, max(top_k * 3, top_k))
        if search_k <= 0:
            raise RAGException(ErrorType.RETRIEVAL_EMPTY, "FAISS index is empty.")

        distances, indices = self.index.search(query_emb, search_k)

        passages: list[Passage] = []
        seen: set[int] = set()
        for dist, idx in zip(distances[0], indices[0]):
            pos = int(idx)
            if pos < 0 or pos >= len(self.chunk_pids):
                continue
            pid = int(self.chunk_pids[pos])
            if pid in seen or pid not in self.passage_map:
                continue
            seen.add(pid)
            passages.append(Passage(passage_id=pid, content=self.passage_map[pid], score=float(dist)))
            if len(passages) == top_k:
                break

        return passages

    async def __call__(self, request: RetrieveRequest) -> RetrieveResponse:
        try:
            passages = await asyncio.to_thread(
                self._search_sync, request.query_embedding, request.top_k
            )
            if not passages:
                raise RAGException(ErrorType.RETRIEVAL_EMPTY, "No passages retrieved.")
            return RetrieveResponse(passages=passages)
        except RAGException:
            raise
        except Exception as exc:
            raise RAGException(ErrorType.RETRIEVAL_EMPTY, f"Retrieval failed: {exc}") from exc

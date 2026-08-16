import json
import faiss
import polars as pl
from tenacity import retry, stop_after_attempt
from harness.schemas import RetrieveRequest, RetrieveResponse, Passage
from harness.error import RAGException, ErrorType

class RetrieverComponent:
    def __init__(self, index_path="data/processed/index.faiss", corpus_path="data/processed/corpus.parquet", pids_path="data/processed/chunk_pids.json"):
        try:
            self.index = faiss.read_index(index_path)
            corpus_df = pl.read_parquet(corpus_path)
            self.passage_map = dict(zip(corpus_df["passage_id"], corpus_df["content"]))
            with open(pids_path, "r") as f:
                self.chunk_pids = json.load(f)
        except Exception:
            pass

    @retry(stop=stop_after_attempt(2))
    async def __call__(self, request: RetrieveRequest) -> RetrieveResponse:
        import numpy as np
        try:
            query_emb = np.array([request.query_embedding], dtype=np.float32)
            distances, indices = self.index.search(query_emb, request.top_k * 3) # retrieve more to deduplicate
            
            passages = []
            seen = set()
            for dist, idx in zip(distances[0], indices[0]):
                if idx == -1:
                    continue
                pid = self.chunk_pids[int(idx)]
                if pid not in seen and pid in self.passage_map:
                    seen.add(pid)
                    passages.append(Passage(passage_id=pid, content=self.passage_map[pid], score=float(dist)))
                    if len(passages) == request.top_k:
                        break
            
            if not passages:
                raise RAGException(ErrorType.RETRIEVAL_EMPTY, "No passages retrieved")
                
            return RetrieveResponse(passages=passages)
        except RAGException:
            raise
        except Exception as e:
            raise RAGException(ErrorType.RETRIEVAL_EMPTY, f"Retrieval failed: {str(e)}")

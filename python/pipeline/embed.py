import asyncio
import os
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from harness.error import ErrorType, RAGException
from harness.schemas import EmbedRequest, EmbedResponse
from pipeline.paths import DEFAULT_MODEL_DIR


def mean_pool_and_normalize(last_hidden_state: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    mask_expanded = np.expand_dims(attention_mask, -1).astype(last_hidden_state.dtype)
    sum_embeddings = np.sum(last_hidden_state * mask_expanded, axis=1)
    sum_mask = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
    embedding = sum_embeddings / sum_mask
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    return embedding / np.clip(norms, a_min=1e-9, a_max=None)


class EmbedderComponent:
    def __init__(self, model_dir: Optional[str | Path] = None):
        resolved_dir = Path(model_dir) if model_dir is not None else Path(
            os.environ.get("ONNX_MODEL_DIR", DEFAULT_MODEL_DIR)
        )
        model_path = resolved_dir / "model_quantized.onnx"

        if not model_path.exists():
            raise RAGException(
                ErrorType.CONFIG_ERROR,
                f"Quantized ONNX model not found at {model_path}. Run scripts/export_onnx.py first.",
            )

        self.tokenizer = AutoTokenizer.from_pretrained(str(resolved_dir))
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = os.cpu_count() or 4
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.has_token_type_ids = "token_type_ids" in [inp.name for inp in self.session.get_inputs()]

    def _embed_sync(self, text: str) -> list[float]:
        inputs = self.tokenizer(text, return_tensors="np", truncation=True, max_length=512)
        ort_inputs = {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
        }
        if self.has_token_type_ids:
            ort_inputs["token_type_ids"] = inputs.get(
                "token_type_ids", np.zeros_like(inputs["input_ids"])
            )

        ort_outs = self.session.run(None, ort_inputs)
        embedding = mean_pool_and_normalize(ort_outs[0], inputs["attention_mask"])
        return embedding[0].astype(np.float32).tolist()

    async def __call__(self, request: EmbedRequest) -> EmbedResponse:
        text = request.text.strip()
        if not text:
            raise RAGException(ErrorType.EMBED_FAIL, "Query text is empty.")
        try:
            vector = await asyncio.to_thread(self._embed_sync, text)
            return EmbedResponse(embedding=vector)
        except RAGException:
            raise
        except Exception as exc:
            raise RAGException(ErrorType.EMBED_FAIL, f"Embedding failed: {exc}") from exc

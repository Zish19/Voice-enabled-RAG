import os
import time
from typing import List
from transformers import AutoTokenizer
import onnxruntime as ort
from tenacity import retry, stop_after_attempt
from harness.schemas import EmbedRequest, EmbedResponse
from harness.error import RAGException, ErrorType

class EmbedderComponent:
    def __init__(self, model_dir=None):
        try:
            if model_dir is None:
                if os.path.exists("pipeline/models/onnx-int8"):
                    model_dir = "pipeline/models/onnx-int8"
                else:
                    model_dir = "models/onnx-int8"
                    
            model_path = os.path.join(model_dir, "model_quantized.onnx")
            if not os.path.exists(model_path):
                from scripts.export_onnx import export_model
                export_model()
                model_dir = "models/onnx-int8"
                model_path = os.path.join(model_dir, "model_quantized.onnx")
                
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            
            # CPU Execution Provider
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = os.cpu_count() or 4
            self.session = ort.InferenceSession(model_path, sess_options, providers=["CPUExecutionProvider"])
        except Exception:
            pass

    @retry(stop=stop_after_attempt(2))
    async def __call__(self, request: EmbedRequest) -> EmbedResponse:
        try:
            inputs = self.tokenizer(request.text, return_tensors="np", truncation=True, max_length=512)
            ort_inputs = {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"],
            }
            if "token_type_ids" in [i.name for i in self.session.get_inputs()]:
                if "token_type_ids" in inputs:
                    ort_inputs["token_type_ids"] = inputs["token_type_ids"]
                else:
                    import numpy as np
                    ort_inputs["token_type_ids"] = np.zeros_like(inputs["input_ids"])
                
            ort_outs = self.session.run(None, ort_inputs)
            
            # Mean pooling over last hidden state
            # last_hidden_state is usually the first output in our export
            last_hidden_state = ort_outs[0]
            attention_mask = inputs["attention_mask"]
            
            import numpy as np
            # Expansion for broadcasting
            mask_expanded = np.expand_dims(attention_mask, -1)
            sum_embeddings = np.sum(last_hidden_state * mask_expanded, axis=1)
            sum_mask = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
            embedding = sum_embeddings / sum_mask
            
            # Normalize
            norms = np.linalg.norm(embedding, axis=1, keepdims=True)
            embedding = embedding / norms
            
            return EmbedResponse(embedding=embedding[0].tolist())
        except Exception as e:
            raise RAGException(ErrorType.EMBED_FAIL, str(e))

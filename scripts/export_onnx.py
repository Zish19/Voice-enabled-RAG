import os
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_SAVE_DIR = REPO_ROOT / "models" / "onnx-int8"


def export_model(model_id: str = DEFAULT_MODEL_ID, save_dir: Path = DEFAULT_SAVE_DIR) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()
    tokenizer.save_pretrained(str(save_dir))

    dummy_input = "This is a dummy sentence for ONNX export."
    inputs = tokenizer(dummy_input, return_tensors="pt")
    token_type_ids = inputs.get("token_type_ids", torch.zeros_like(inputs["input_ids"]))

    model_path = save_dir / "model.onnx"
    quantized_path = save_dir / "model_quantized.onnx"

    print("Exporting to ONNX...")
    torch.onnx.export(
        model,
        (inputs["input_ids"], inputs["attention_mask"], token_type_ids),
        str(model_path),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["last_hidden_state", "pooler_output"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "token_type_ids": {0: "batch_size", 1: "sequence_length"},
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
            "pooler_output": {0: "batch_size"},
        },
        opset_version=14,
        do_constant_folding=True,
    )

    print("Quantizing to INT8...")
    quantize_dynamic(
        model_input=str(model_path),
        model_output=str(quantized_path),
        weight_type=QuantType.QUInt8,
    )

    if os.environ.get("KEEP_FP32_ONNX") != "1" and model_path.exists():
        model_path.unlink()

    print(f"Export complete: {quantized_path}")


if __name__ == "__main__":
    export_model()

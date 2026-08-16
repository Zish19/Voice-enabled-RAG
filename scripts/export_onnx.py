import os
import torch
from transformers import AutoTokenizer, AutoModel
import onnxruntime
from onnxruntime.quantization import quantize_dynamic, QuantType

def export_model():
    model_id = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    save_dir = "models/onnx-int8"
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    
    # Save tokenizer
    tokenizer.save_pretrained(save_dir)
    
    dummy_input = "This is a dummy sentence for ONNX export."
    inputs = tokenizer(dummy_input, return_tensors="pt")
    
    model_path = os.path.join(save_dir, "model.onnx")
    quantized_path = os.path.join(save_dir, "model_quantized.onnx")
    
    print("Exporting to ONNX...")
    torch.onnx.export(
        model,
        (inputs["input_ids"], inputs["attention_mask"], inputs.get("token_type_ids", torch.zeros_like(inputs["input_ids"]))),
        model_path,
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["last_hidden_state", "pooler_output"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "token_type_ids": {0: "batch_size", 1: "sequence_length"},
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
            "pooler_output": {0: "batch_size"}
        },
        opset_version=14,
        do_constant_folding=True,
    )
    
    print("Quantizing to INT8...")
    quantize_dynamic(
        model_input=model_path,
        model_output=quantized_path,
        weight_type=QuantType.QUInt8,
    )
    
    print("Export complete.")

if __name__ == "__main__":
    export_model()

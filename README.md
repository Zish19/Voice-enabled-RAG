# voice-rag-msmarco-xi

## What it does

This system is a voice-enabled Retrieval-Augmented Generation application. It accepts spoken queries in Hindi (or English). It transcribes the audio, retrieves relevant Hindi passages from an indexed subset of the ai4bharat/MSMARCO-XI dataset, and generates a grounded answer based strictly on the retrieved passages.

## Architecture

```text
Voice Input
   |
   v
[ Groq Whisper STT ] -> Text Query
                              |
      +-----------------------+-----------------------+
      |                                               |
      v                                               v
[ ONNX Embedder ]                               [ Guardrails ]
(MiniLM int8 CPU)                           (Input Safety Check)
      |                                               |
      v                                               |
[ FAISS Vector Search ]                               |
(in-process, FlatIP)                                  |
      |                                               |
      v                                               |
[ Guardrails ] <--------------------------------------+
(Retrieval Gate)
      |
      v
[ Groq Generator ] -> Text Answer + Citations
(Llama 3.1 8B)
      |
      v
[ Guardrails ]
(Groundedness Check)
      |
      v
Final Output
```

## Stack and Licensing

| Component | Technology | License | Justification |
|---|---|---|---|
| API Framework | FastAPI + Uvicorn | MIT | Provides async native endpoints with high throughput. |
| Validation | Pydantic v2 | MIT | Enforces strict schema checking for all stage inputs and outputs. |
| UI | Gradio | Apache 2.0 | Simplifies microphone integration and audio handling. |
| Data Processing | datasets + polars | Apache 2.0 / MIT | Enables streaming dataset inspection and fast out-of-core parquet operations. |
| Embedding Model | sentence-transformers | Apache 2.0 | Provides multilingual representations compatible with ONNX quantization. |
| Quantization | optimum[onnxruntime] | Apache 2.0 | Reduces embedding latency on CPU targets. |
| Vector Index | faiss-cpu | MIT | Allows in-process low-latency similarity search without network hops. |
| Retries | tenacity | Apache 2.0 | Manages stage-level retry budgets explicitly. |
| HTTP Client | httpx | BSD | Supports connection pooling for async API calls. |
| Testing | pytest | MIT | Executes unit tests and latency benchmarks. |

## Data Pipeline

The data pipeline builds a static corpus from the Hindi configuration of the ai4bharat/MSMARCO-XI dataset. It reads the raw parquet files directly. It computes an MD5 hash of the passage content. It groups passages by this hash to ensure uniqueness. It retains approximately 246000 unique passages. The pipeline isolates 1000 queries along with their positively labeled passages. It reserves 500 queries for retrieval evaluation and 500 queries for latency benchmarking.

## Chunking Experiment Results

We evaluated four indexing strategies on the 500 held-out evaluation queries. 

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---|---|---|
| Passage-level (baseline) | 0.3851 | 0.5372 | 0.5912 | 0.4689 |
| Fixed-size (200c, 50 overlap) | 0.3547 | 0.4628 | 0.5304 | 0.4281 |
| Semantic (sentence-level) | 0.3243 | 0.4696 | 0.5135 | 0.4015 |
| Small-to-big (sentences) | 0.3243 | 0.4696 | 0.5135 | 0.4015 |

## Latency Methodology and Results

We define "final output" as the moment the system returns the fully constructed JSON response to the client. STT latency is measured and reported separately from the hot-path budget. The benchmark issues 200 consecutive HTTP requests to the local API server over a single keep-alive connection. The first 5 requests are discarded as warm-up.

| Stage | P50 | P70 | P95 | P99 | P100 |
|---|---|---|---|---|---|
| Query Embedding | 15.62ms | 16.63ms | 19.34ms | 23.36ms | 34.22ms |
| FAISS Search | 1.00ms | 1.00ms | 1.00ms | 2.00ms | 2.00ms |
| Generator | 81.33ms | 82.50ms | 88.66ms | 95.84ms | 100.95ms |
| Total Hot Path | 98.96ms | 101.14ms | 108.96ms | 120.30ms | 134.33ms |

## Harness and Error Taxonomy

The orchestrator enforces a single-retry budget via `tenacity` on all external calls. Errors are mapped to a structured taxonomy. The UI intercepts these and displays appropriate refusal states.

Taxonomy:
* `STT_FAIL`: Audio transcription failed or timed out.
* `EMBED_FAIL`: Local ONNX inference timed out.
* `RETRIEVAL_EMPTY`: Vector search returned zero matches.
* `LLM_TIMEOUT`: Generator API exceeded time budget.
* `LLM_ERROR`: Generator API returned a 5xx or 4xx error.
* `GUARDRAIL_REFUSED`: Request failed safety or confidence checks.
* `UNGROUNDED_ANSWER`: Model failed to cite a retrieved passage.

## Guardrail Design and Calibration

We implement three strict guardrails.
1. **Input Safety Check**: An asynchronous routine scans the query for malicious intent. It executes concurrently with the embedding stage.
2. **Retrieval Gate**: If the top retrieved passage has a cosine similarity below 0.35, the pipeline halts. This threshold was selected by comparing similarity distributions against random off-topic queries.
3. **Groundedness Check**: The generator must include a valid passage ID in its output. If the cited ID does not exist in the retrieved set or replies NOT_FOUND, the answer is refused.

## How to Run Locally

Install the required packages:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set your API keys:
```bash
export GROQ_API_KEY="your_groq_api_key"
```

Start the application:
```bash
python run.py
```

## How to Deploy

To deploy to Hugging Face Spaces:
1. Create a new Space. Choose Gradio as the SDK.
2. Push the repository contents to the Space.
3. Add `GROQ_API_KEY` to the Space Secrets.
4. Configure the Space to use `run.py` as the entrypoint.

## Known Limitations

1. Semantic splitting currently uses a heuristic sentence tokenizer based on punctuation. It does not perform actual embedding comparisons due to latency constraints during index build.
2. The ONNX embedder runs on the CPU. Under heavy concurrent load, P99 latency will degrade due to thread contention.
3. The generation prompt is constrained to 100 tokens. Complex queries requiring lengthy multi-paragraph synthesis will be truncated.

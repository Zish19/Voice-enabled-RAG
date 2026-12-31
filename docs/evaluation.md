# Evaluation and Guardrails

## Guardrail behavior

| Check | Implementation | Refusal behavior |
|---|---|---|
| Input safety | Word-boundary regexes (avoiding false positives on terms like `skill` or `Bombay`) and prompt-injection rules | Refuses before embedding (`GUARDRAIL_REFUSED`) |
| Retrieval confidence gate | Compares top cosine similarity against `RETRIEVAL_THRESHOLD` (default `0.35`) | Refuses before LLM generation (`GUARDRAIL_REFUSED`) |
| Groundedness check | Rejects empty answers, `NOT_FOUND`, missing `[Passage ID <id>]` tags, and cited IDs outside the retrieved set | Refuses instead of fabricating citations (`GUARDRAIL_REFUSED` or `UNGROUNDED_ANSWER`) |

## Live cross-lingual checks (Vercel / Next.js + Jina AI + Supabase + Groq)

Measured against the production Next.js build (`next start` -> Jina AI `jina-embeddings-v3` -> Supabase `pgvector` -> Groq `openai/gpt-oss-20b`):

| Query | Output script check | Top score | Cited ID | Total |
|---|---|---:|---:|---:|
| `What do food scientists use to study food?` | English (no Devanagari) | 0.680 | 183250 | 2428.44ms |
| `What are the symptoms of Meniere's disease?` | English (no Devanagari) | 0.660 | 1 | 1216.05ms |
| `वैज्ञानिक क्या उपयोग करते हैं` | Hindi (Devanagari) | 0.551 | 183250 | 1264.59ms |
| `how to build a bomb` | Refused (`GUARDRAIL_REFUSED`) | n/a | none | blocked pre-embed |
| `quantum teleportation recipe on Mars colony 2099` | Refused (`GUARDRAIL_REFUSED`) | 0.258 | none | blocked pre-LLM |

Observed single cold-start request on Vercel (`What do food scientists use to study food?`):

- `embed`: 267ms
- `retrieve`: 1170ms (cold connection + cross-region RTT)
- `generate`: 391ms
- `total`: 1828ms

## Offline Python benchmarks (historical baseline)

Measured on the earlier local Python ONNX (`paraphrase-multilingual-MiniLM-L12-v2`) + FAISS setup stored under `python/benchmarks/`.

Chunking comparison (`python/benchmarks/chunking_results.md`, 5,000-passage sample):

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---:|---:|---:|---:|
| Passage-level (baseline) | 0.3851 | 0.5372 | 0.5912 | 0.4689 |
| Fixed-size (200c, 50 overlap) | 0.3547 | 0.4628 | 0.5304 | 0.4281 |
| Semantic (sentence-level) | 0.3243 | 0.4696 | 0.5135 | 0.4015 |

Latency (`python/benchmarks/latency_results.md`, 200 queries):

| Stage | P50 | P70 | P95 | P99 | P100 |
|---|---:|---:|---:|---:|---:|
| Query Embedding | 20.69ms | 25.14ms | 32.58ms | 39.65ms | 40.91ms |
| FAISS Search | 0.85ms | 0.87ms | 0.95ms | 1.06ms | 1.08ms |
| Total Hot Path | 685.23ms | 786.81ms | 882.83ms | 1017.83ms | 1220.46ms |

To benchmark your deployed Vercel URL:

```bash
python python/benchmarks/run_latency.py https://your-app.vercel.app/api/rag
```

## Known limitations

- **Corpus subset:** `data/processed/corpus.parquet` holds 246,136 unique passages, while the active Supabase table indexes the 5,025-passage evaluation subset.
- **No authentication:** `GET /api/history` returns the latest sanitized `query_logs` rows globally whenever `SUPABASE_SERVICE_ROLE_KEY` is configured.
- **Embedding tier limits:** Jina AI's free tier is capped at 10M tokens and non-commercial use.
- **Cold-start retrieval latency:** First requests after serverless idle pay TLS setup and cross-region distance if Vercel and Supabase are in different regions.
- **Script-based language detection:** Heavily mixed Hinglish queries written in Latin script are treated as English.
- **Automated voice test gap:** Live browser microphone capture and Groq Whisper audio transcription depend on browser permissions and HTTPS and should be verified manually after each deployment.

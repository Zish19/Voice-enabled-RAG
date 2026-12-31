# Voice RAG (MSMARCO-XI)

Voice and text Retrieval-Augmented Generation over Hindi passages from [`ai4bharat/MSMARCO-XI`](https://huggingface.co/datasets/ai4bharat/MSMARCO-XI).

The runtime app is built with Next.js, TypeScript, Yarn, and Supabase (`pgvector`) so the entire frontend and API deploy cleanly to Vercel. The original Python backend, ONNX export script, and benchmark scripts are preserved and fixed under `python/` and `scripts/` for offline data preparation and local experimentation.

## Architecture

```mermaid
flowchart TD
    A[Browser UI<br/>Text or MediaRecorder Audio] --> B[POST /api/rag]
    B -->|Audio only| C[Groq Whisper<br/>whisper-large-v3-turbo]
    C --> D[Input Safety Check]
    B -->|Text| D
    D --> E[Jina AI Embeddings<br/>jina-embeddings-v3, 384-dim]
    E --> F[Supabase pgvector<br/>match_passages RPC]
    F --> G[Retrieval Confidence Gate]
    G --> H[Groq Chat Completion<br/>openai/gpt-oss-20b]
    H --> I[Groundedness & Citation Check]
    I --> J[Cited Answer + Optional Query Log]
```

## Repository structure

```text
.
├── src/
│   ├── app/
│   │   ├── api/health/route.ts    # Runtime env and Supabase readiness check
│   │   ├── api/history/route.ts   # Recent logged queries (requires service role key)
│   │   ├── api/rag/route.ts       # Voice/text RAG endpoint (JSON or multipart form)
│   │   ├── globals.css            # Minimal neutral theme (light and dark)
│   │   ├── layout.tsx
│   │   └── page.tsx
│   ├── components/
│   │   └── VoiceRagClient.tsx     # Minimal text input + microphone recorder UI
│   └── lib/
│       ├── config.ts              # Env parsing and readiness checks
│       ├── embed.ts               # Jina AI /v1/embeddings client (384-dim, normalized)
│       ├── errors.ts              # Error codes, RAGError, retry helpers
│       ├── generate.ts            # Groq completion and strict citation extraction
│       ├── guardrails.ts          # Safety regexes, retrieval gate, groundedness check
│       ├── pipeline.ts            # End-to-end orchestration and stage timings
│       ├── retrieve.ts            # Supabase pgvector RPC call
│       ├── schemas.ts             # Zod schemas and TypeScript interfaces
│       ├── stt.ts                 # Groq Whisper transcription
│       └── supabase.ts            # Anon/service-role clients and query logging
├── supabase/
│   └── migrations/0001_init.sql   # pgvector extension, passages, query_logs, match_passages, RLS
├── scripts/
│   ├── export-supabase-seed.py    # Extracts indexed passages + 384-dim vectors from FAISS to JSONL
│   ├── seed-supabase.ts           # Re-embeds passages with Jina AI and upserts into public.passages
│   ├── export_onnx.py             # Exports quantized ONNX embedding model for local Python use
│   └── style_lint.py              # Blocks emojis, en/em dashes, and filler phrases
├── data/processed/                # Preprocessed MSMARCO-XI corpus, FAISS index, eval splits
├── python/                        # Restructured and bug-fixed local FastAPI/Gradio pipeline & benchmarks
├── tests/
│   ├── ts/rag.test.ts             # Vitest unit tests
│   ├── test_pipeline.py           # Pytest unit tests for Python pipeline helpers
│   └── test_style.py              # Runs scripts/style_lint.py
├── package.json
├── yarn.lock
└── vercel.json
```

## Required environment variables

Copy `.env.example` to `.env.local` for local runs, and configure the same variables in Vercel Project Settings.

| Variable | Required | Used for | Where to get it |
|---|---|---|---|
| `GROQ_API_KEY` | Yes | Whisper STT (`whisper-large-v3-turbo`) and LLM generation (`openai/gpt-oss-20b`) | https://console.groq.com/keys |
| `JINA_API_KEY` | Yes | Multilingual 384-dim embeddings (`jina-embeddings-v3`, `retrieval.query` at query time, `retrieval.passage` when seeding) | https://jina.ai/embeddings/ (free tier, no card required) |
| `NEXT_PUBLIC_SUPABASE_URL` | Yes | Supabase project base URL (without `/rest/v1/`) | Supabase Dashboard > Project Settings > API |
| `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Yes | Public read-only access to `public.passages` and `match_passages` (`sb_publishable_...` or anon key) | Supabase Dashboard > Project Settings > API |
| `SUPABASE_SERVICE_ROLE_KEY` | Recommended | Required for `yarn seed` and server-side `query_logs` history (`sb_secret_...` or service role key, server only) | Supabase Dashboard > Project Settings > API |

Optional tunables (defaults shown):

- `GROQ_MODEL=openai/gpt-oss-20b`
- `GROQ_STT_MODEL=whisper-large-v3-turbo`
- `EMBEDDING_MODEL=jina-embeddings-v3`
- `EMBEDDING_API_URL` (override if using another OpenAI-compatible embeddings endpoint)
- `RETRIEVAL_THRESHOLD=0.35`
- `TOP_K=5`
- `LLM_TIMEOUT_SECONDS=15`
- `STT_TIMEOUT_SECONDS=20`
- `EMBED_TIMEOUT_SECONDS=15`
- `LLM_MAX_TOKENS=1024`

## Supabase setup

1. Create a Supabase project.
2. Open the SQL Editor and run [`supabase/migrations/0001_init.sql`](supabase/migrations/0001_init.sql). This enables `vector`, creates `public.passages` (`vector(384)` with HNSW cosine index), creates `public.query_logs`, defines `public.match_passages`, and enables Row Level Security.
3. Export the 5,025 indexed passages and normalized 384-dim vectors from `data/processed/` (does not require `torch` or `faiss-cpu`):

```bash
yarn seed:export
```

4. Re-embed the 5,025 passages with Jina AI (`retrieval.passage`, 384-dim) and upload them into Supabase (requires `JINA_API_KEY`, `NEXT_PUBLIC_SUPABASE_URL`, and `SUPABASE_SERVICE_ROLE_KEY` in `.env.local`):

```bash
yarn seed
```

To upload precomputed `paraphrase-multilingual-MiniLM-L12-v2` vectors from the JSONL file instead, pass `yarn seed --use-file-embeddings`.

Note: `data/processed/corpus.parquet` contains 246,136 unique passages from `ai4bharat/MSMARCO-XI`. The prebuilt `data/processed/index.faiss` indexes a 5,025-passage evaluation subset (all eval-relevant passages plus sampled passages).

## Local development

Prerequisites: Node.js 20+, Yarn 1.22+, and Python 3.10+ (only for seed export, style lint, or offline scripts).

```bash
yarn install --frozen-lockfile
cp .env.example .env.local
# fill in GROQ_API_KEY, JINA_API_KEY, and Supabase variables
yarn dev
```

Open `http://localhost:3000`.

### Checks

```bash
yarn typecheck
yarn lint
yarn test
yarn build
yarn test:py
yarn style
```

## Deploying to Vercel

1. Run the Supabase migration and `yarn seed` first so `public.passages` contains the 5,025 indexed vectors.
2. Import this GitHub repository into Vercel.
3. Vercel detects `nextjs` from `vercel.json` and runs `yarn install --frozen-lockfile` and `yarn build`.
4. Add `GROQ_API_KEY`, `JINA_API_KEY`, `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_ANON_KEY`, and `SUPABASE_SERVICE_ROLE_KEY` in Vercel Environment Variables.
5. Deploy. Check `/api/health` after deployment to confirm all required variables are present.

## Guardrails

- Input safety: regex checks with word boundaries to avoid false positives on words like `skill` or `Bombay`, plus basic prompt-injection checks.
- Retrieval gate: refuses queries whose top cosine similarity score falls below `RETRIEVAL_THRESHOLD` (`0.35` by default).
- Groundedness check: refuses `NOT_FOUND` answers, empty outputs, uncited answers, and answers citing IDs not present in the retrieved passages. No citations are fabricated.

## Offline benchmarks

Measured previously against the local Python FAISS pipeline in [`python/benchmarks/`](python/benchmarks/):

Chunking comparison (`python/benchmarks/chunking_results.md`, 5,000-passage sample):

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---:|---:|---:|---:|
| Passage-level (baseline) | 0.3851 | 0.5372 | 0.5912 | 0.4689 |
| Fixed-size (200c, 50 overlap) | 0.3547 | 0.4628 | 0.5304 | 0.4281 |
| Semantic (sentence-level) | 0.3243 | 0.4696 | 0.5135 | 0.4015 |

Latency (`python/benchmarks/latency_results.md`, 200 queries on local FAISS + ONNX):

| Stage | P50 | P70 | P95 | P99 | P100 |
|---|---:|---:|---:|---:|---:|
| Query Embedding | 20.69ms | 25.14ms | 32.58ms | 39.65ms | 40.91ms |
| FAISS Search | 0.85ms | 0.87ms | 0.95ms | 1.06ms | 1.08ms |
| Total Hot Path | 685.23ms | 786.81ms | 882.83ms | 1017.83ms | 1220.46ms |

Cloud Vercel + Jina AI + Supabase latency will differ based on network round trips and cold starts. Re-run `python python/benchmarks/run_latency.py https://your-app.vercel.app/api/rag` after deploying to measure your environment.

Sample local production build timings (`next start` -> Jina AI -> Supabase -> Groq `openai/gpt-oss-20b`):

| Query | Top score | Embed | Retrieve | Generate | Total |
|---|---:|---:|---:|---:|---:|
| Hindi (`वैज्ञानिक क्या उपयोग करते हैं`) | 0.551 | 569.22ms | 633.50ms | 502.66ms | 1705.82ms |
| English cross-lingual (Northwood 2010 population) | 0.665 | 477.32ms | 204.50ms | 445.82ms | 1127.85ms |

## Optional local Python API

The local FastAPI backend remains under `python/` for offline ONNX/FAISS runs:

```bash
pip install -r python/requirements.txt
python scripts/export_onnx.py
python python/run.py
```

Set `ENABLE_GRADIO=1` if you also want the legacy Gradio UI mounted at `/ui`.

## Key fixes in this refactor

- Removed substring citation matching (`str(pid) in answer`), fabricated top-passage citations, and chain-of-thought `reasoning` leakage into user-facing answers.
- Removed the invalid `SARVAM_API_KEY` fallback being sent to the Groq Whisper endpoint and added MIME type detection from uploaded audio filenames.
- Sent `reasoning_effort` only for models that support it (`gpt-oss`, `qwen3`) so switching `GROQ_MODEL` to Llama models does not trigger HTTP 400.
- Fixed silent exception swallowing in Python `EmbedderComponent` and `RetrieverComponent`, zero-norm division in embedding normalization, blocking CPU calls inside async handlers, and unclosed `httpx.AsyncClient` instances.
- Replaced hardcoded `localhost:7860` and missing `requests` dependency in Gradio UI with `httpx`, dynamic `API_BASE_URL`/`PORT`, request timeouts, and HTML escaping.
- Replaced the dummy `asyncio.sleep(0.01)` and naive substring safety checks with word-boundary regexes and configurable `RETRIEVAL_THRESHOLD`.
- Fixed unique temporary audio file handling, 25 MB upload limits, and skipped STT when `query_text` is already supplied.
- Removed unused `CEREBRAS_API_KEY` from `.env.example`, fixed the `Cerebras Gen` label in `run_latency.py`, and fixed negative slice risk and model path mismatch in `chunking.py`.
- Aligned README benchmark figures and default model names with the actual benchmark files and code.

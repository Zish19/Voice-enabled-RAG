# Voice RAG (MSMARCO-XI)

Voice and text Retrieval-Augmented Generation over Hindi passages from [`ai4bharat/MSMARCO-XI`](https://huggingface.co/datasets/ai4bharat/MSMARCO-XI). Ask in English or Hindi (typed or spoken); the app retrieves relevant Hindi passages via `pgvector`, enforces citation and confidence guardrails, and replies strictly in the language of your question.

Built with Next.js 15, TypeScript, Yarn, Tailwind CSS v4, Supabase (`pgvector`), Jina AI embeddings, and Groq inference so the full app deploys to Vercel without a Python runtime. The original Python backend, ONNX export script, and evaluation benchmarks live under `python/` and `scripts/`.

## Stack

| Layer | Technology | Role |
|---|---|---|
| Frontend & API | Next.js 15 (App Router), React 19, TypeScript | Minimal UI (`2.87 kB` route) and Node.js API routes on Vercel |
| Package manager | Yarn 1.22 | Locked installs (`yarn.lock`) |
| Speech-to-text | Groq `whisper-large-v3-turbo` | Multilingual transcription from browser `MediaRecorder` audio |
| Embeddings | Jina AI `jina-embeddings-v3` (384-dim) | Asymmetric `retrieval.passage` / `retrieval.query` normalized vectors |
| Vector store | Supabase Postgres + `pgvector` | HNSW cosine index, `match_passages` RPC, optional `query_logs` |
| Generation | Groq `openai/gpt-oss-20b` | Low-latency grounded synthesis with strict `[Passage ID <id>]` citations |
| Validation | Zod (TS) and Pydantic v2 (Python) | Request and response schema checks |
| Testing | Vitest, Pytest, ESLint, custom style linter | Unit tests, typecheck, and no-emoji / no-dash / no-filler enforcement |

## Architecture

```mermaid
flowchart TD
    A[Browser UI<br/>Text or MediaRecorder Audio] --> B[POST /api/rag]
    B -->|Audio only| C[Groq Whisper<br/>whisper-large-v3-turbo]
    C --> D[Input Safety & Language Check]
    B -->|Text| D
    D --> E[Jina AI /v1/embeddings<br/>jina-embeddings-v3, 384-dim]
    E --> F[Supabase pgvector<br/>match_passages RPC]
    F --> G[Retrieval Confidence Gate]
    G --> H[Groq Chat Completions<br/>openai/gpt-oss-20b]
    H --> I[Groundedness & Citation Check]
    I --> J[Cited Answer in Query Language]
    I -.-> K[Supabase query_logs<br/>optional, service role]
```

## Key design decisions

- **Serverless-compatible retrieval:** Moving vector search from in-process FAISS + local ONNX to Supabase `pgvector` + Jina AI removes `torch`, `onnxruntime`, and `faiss-cpu` from Vercel serverless bundles.
- **Asymmetric normalized embeddings:** Passages are indexed with `task: "retrieval.passage"` and queries with `task: "retrieval.query"` at 384 dimensions with L2 normalization, keeping Supabase `vector(384)` storage compact and allowing cosine similarity via `1 - (embedding <=> query_embedding)`.
- **Deterministic reply-language routing:** Because the corpus is in Hindi, cross-lingual models tend to mirror the passage script even when asked in English. `detectQueryLanguage` counts words per script (Devanagari vs Latin, avoiding matra inflation) and pins the required output language in both the system and user prompts.
- **Strict groundedness, no fabricated citations:** Citations are parsed with a `[Passage ID <id>]` regex against retrieved IDs only (never substring matching). Uncited answers, invalid IDs, `NOT_FOUND`, and low-similarity retrievals are refused rather than patched with a fake fallback citation.
- **Safe defaults for multi-model switching:** `reasoning_effort` is only sent for reasoning models (`gpt-oss`, `qwen3`), preventing HTTP 400 errors if `GROQ_MODEL` is changed to a non-reasoning model. Chain-of-thought `reasoning` content is never returned as the user answer.
- **Graceful history logging:** `query_logs` has RLS enabled with no anonymous policies. Only server routes with `SUPABASE_SERVICE_ROLE_KEY` read or write logs; without that key, search still works through the publishable/anon key on `public.passages`.

## Guardrails

| Stage | Rule | Outcome |
|---|---|---|
| Input safety | Word-boundary regexes (no false positives on `skill` or `Bombay`) and prompt-injection patterns | `refused: true`, `GUARDRAIL_REFUSED` |
| Retrieval gate | Top cosine similarity below `RETRIEVAL_THRESHOLD` (default `0.35`) | `refused: true`, `GUARDRAIL_REFUSED` |
| Groundedness | Empty answer, `NOT_FOUND`, missing citation, or citation outside retrieved passage IDs | `refused: true`, `UNGROUNDED_ANSWER` or `GUARDRAIL_REFUSED` |
| Upload limits | Rejects empty audio and files over 25 MB (Groq Whisper limit); skips STT if `query_text` is provided | HTTP 400 / 413, `STT_FAIL` |

## API reference

### `GET /api/health`

Reports runtime readiness without exposing secret values.

```json
{
  "status": "ok",
  "missing": [],
  "model": "openai/gpt-oss-20b",
  "embedding_model": "jina-embeddings-v3",
  "stt_model": "whisper-large-v3-turbo",
  "supabase_configured": true,
  "history_enabled": true
}
```

### `POST /api/rag`

Accepts either `application/json` (`{ "query_text": "...", "top_k": 5 }`) or `multipart/form-data` (`audio` file and/or `query_text`, optional `top_k`).

Example response:

```json
{
  "answer": "[Passage ID 183250] Food scientists use chemistry, biology, and other sciences to study the fundamental components of food. They analyze nutritional content, discover new food sources, and research ways to make processed foods safer and healthier.",
  "transcript": null,
  "passages": [
    {
      "passage_id": 183250,
      "content": "...",
      "score": 0.68
    }
  ],
  "cited_ids": [183250],
  "refused": false,
  "error": null,
  "timings": {
    "safety": 0.2,
    "embed": 267,
    "retrieve": 1170,
    "generate": 391,
    "total": 1828
  }
}
```

### `GET /api/history?limit=8`

Returns recent sanitized entries from `public.query_logs` when `SUPABASE_SERVICE_ROLE_KEY` is configured; otherwise returns `{ "entries": [] }`.

## Sample cross-lingual checks

Verified live against the production Next.js build (`next start` -> Jina AI -> Supabase -> Groq `openai/gpt-oss-20b`):

| Query | Language check | Top score | Cited ID | Total |
|---|---|---:|---:|---:|
| `What do food scientists use to study food?` | English answer | 0.680 | 183250 | 2428.44ms |
| `What are the symptoms of Meniere's disease?` | English answer | 0.660 | 1 | 1216.05ms |
| `वैज्ञानिक क्या उपयोग करते हैं` | Hindi (Devanagari) answer | 0.551 | 183250 | 1264.59ms |

One live Vercel request (`What do food scientists use to study food?`) recorded `embed 267ms`, `retrieve 1170ms`, `generate 391ms`, `total 1828ms` on a cold function invocation. Matching your Vercel function region to your Supabase project region reduces cross-region retrieval RTT.

## Environment variables

Copy `.env.example` to `.env.local` for local runs and set the same keys in Vercel Project Settings.

| Variable | Required | Purpose | Where to get it |
|---|---|---|---|
| `GROQ_API_KEY` | Yes | Whisper STT and LLM chat completions | https://console.groq.com/keys |
| `JINA_API_KEY` | Yes | 384-dim multilingual embeddings (`jina-embeddings-v3`, no card required for free tier) | https://jina.ai/embeddings/ |
| `NEXT_PUBLIC_SUPABASE_URL` | Yes | Supabase project base URL (omit `/rest/v1/`) | Supabase Dashboard > Project Settings > API |
| `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Yes | Public read access to `passages` (`sb_publishable_...` or anon key) | Supabase Dashboard > Project Settings > API |
| `SUPABASE_SERVICE_ROLE_KEY` | Recommended | Required for `yarn seed` and `query_logs` (`sb_secret_...` or service role key, server only) | Supabase Dashboard > Project Settings > API |

Optional tunables and defaults:

- `GROQ_MODEL=openai/gpt-oss-20b`
- `GROQ_STT_MODEL=whisper-large-v3-turbo`
- `EMBEDDING_MODEL=jina-embeddings-v3`
- `EMBEDDING_API_URL=https://api.jina.ai/v1/embeddings`
- `RETRIEVAL_THRESHOLD=0.35`
- `TOP_K=5`
- `LLM_TIMEOUT_SECONDS=15`, `STT_TIMEOUT_SECONDS=20`, `EMBED_TIMEOUT_SECONDS=15`, `LLM_MAX_TOKENS=1024`

## Quick start

### 1. Supabase schema and data seeding

1. Create a Supabase project.
2. Run [`supabase/migrations/0001_init.sql`](supabase/migrations/0001_init.sql) in the SQL Editor (enables `vector`, creates `public.passages` with an HNSW cosine index, creates `public.query_logs`, defines `match_passages`, and enables RLS).
3. Export the 5,025 indexed passages from `data/processed/` (uses `polars` and `numpy`; no `torch` or `faiss-cpu` needed):

```bash
yarn seed:export
```

4. Re-embed with Jina AI (`retrieval.passage`, 384-dim) and upsert into Supabase:

```bash
yarn seed
```

Pass `yarn seed --use-file-embeddings` only if you intend to upload the precomputed `paraphrase-multilingual-MiniLM-L12-v2` vectors stored in the JSONL file.

### 2. Local development

Prerequisites: Node.js 20+, Yarn 1.22+, and Python 3.10+ (for seed export, style lint, or offline scripts).

```bash
yarn install --frozen-lockfile
cp .env.example .env.local
# populate GROQ_API_KEY, JINA_API_KEY, and Supabase variables
yarn dev
```

Open `http://localhost:3000`.

### 3. Deploy to Vercel

1. Complete Supabase migration and seeding first.
2. Import this repository into Vercel (`vercel.json` configures `yarn install --frozen-lockfile`, `yarn build`, and a 30s timeout for `/api/rag`).
3. Add `GROQ_API_KEY`, `JINA_API_KEY`, `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_ANON_KEY`, and `SUPABASE_SERVICE_ROLE_KEY` in Vercel Environment Variables.
4. Deploy and check `/api/health` to verify `"status": "ok"`.

## Checks and tests

```bash
yarn typecheck    # TypeScript strict check
yarn lint         # ESLint across src, scripts, and tests/ts
yarn test         # Vitest unit tests (12 tests)
yarn build        # Next.js production build
yarn test:py      # Pytest for Python helpers and style lint (9 tests)
yarn style        # Scans code, SQL, and docs for emojis, en/em dashes, and filler phrases
```

## Offline Python pipeline and benchmarks

The local FastAPI backend, legacy Gradio UI, corpus scripts, and evaluation benchmarks live under `python/`:

```bash
pip install -r python/requirements.txt
python scripts/export_onnx.py
python python/run.py
```

Set `ENABLE_GRADIO=1` to mount the legacy Gradio UI at `/ui`.

Previous offline chunking comparison (`python/benchmarks/chunking_results.md`, 5,000-passage sample):

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---:|---:|---:|---:|
| Passage-level (baseline) | 0.3851 | 0.5372 | 0.5912 | 0.4689 |
| Fixed-size (200c, 50 overlap) | 0.3547 | 0.4628 | 0.5304 | 0.4281 |
| Semantic (sentence-level) | 0.3243 | 0.4696 | 0.5135 | 0.4015 |

Previous offline latency run (`python/benchmarks/latency_results.md`, 200 queries on local ONNX + FAISS):

| Stage | P50 | P70 | P95 | P99 | P100 |
|---|---:|---:|---:|---:|---:|
| Query Embedding | 20.69ms | 25.14ms | 32.58ms | 39.65ms | 40.91ms |
| FAISS Search | 0.85ms | 0.87ms | 0.95ms | 1.06ms | 1.08ms |
| Total Hot Path | 685.23ms | 786.81ms | 882.83ms | 1017.83ms | 1220.46ms |

Re-run the latency benchmark against your deployed app with:

```bash
python python/benchmarks/run_latency.py https://your-app.vercel.app/api/rag
```

## Repository layout

```text
.
├── src/
│   ├── app/
│   │   ├── api/health/route.ts    # Env and Supabase readiness check
│   │   ├── api/history/route.ts   # Recent query_logs entries (service role only)
│   │   ├── api/rag/route.ts       # Voice/text RAG endpoint
│   │   ├── globals.css            # Neutral light/dark theme with Devanagari font fallback
│   │   ├── layout.tsx
│   │   └── page.tsx
│   ├── components/
│   │   └── VoiceRagClient.tsx     # Text box, MediaRecorder capture, sources, and history
│   └── lib/
│       ├── config.ts              # Typed env configuration
│       ├── embed.ts               # Jina AI /v1/embeddings client (384-dim)
│       ├── errors.ts              # Error codes, RAGError, retry helpers
│       ├── generate.ts            # Language detection, Groq completion, citation parser
│       ├── guardrails.ts          # Safety checks, retrieval gate, groundedness check
│       ├── pipeline.ts            # End-to-end orchestration and timings
│       ├── retrieve.ts            # Supabase pgvector RPC wrapper
│       ├── schemas.ts             # Zod schemas and TypeScript types
│       ├── stt.ts                 # Groq Whisper transcription
│       └── supabase.ts            # Anon/service-role clients and query logging
├── supabase/migrations/0001_init.sql
├── scripts/
│   ├── export-supabase-seed.py    # Extracts indexed passages from FAISS + Parquet
│   ├── seed-supabase.ts           # Re-embeds with Jina AI and upserts into Supabase
│   ├── export_onnx.py             # Quantized ONNX exporter for local Python use
│   └── style_lint.py              # Enforces plain, concise repo style
├── data/processed/                # MSMARCO-XI corpus, FAISS index, eval and latency splits
├── python/                        # Local FastAPI/Gradio API, pipeline modules, benchmarks
├── tests/                         # Vitest (ts/) and Pytest suites
├── package.json
├── yarn.lock
└── vercel.json
```

## Known limitations

- `data/processed/corpus.parquet` contains 246,136 unique passages, while the active Supabase index seeds the 5,025-passage evaluation subset.
- Jina AI's free tier is capped at 10M tokens and non-commercial use. Seeding the 5,025 passages used 586,520 tokens (~5.9%).
- There is no user authentication; `GET /api/history` exposes the latest sanitized `query_logs` rows globally whenever `SUPABASE_SERVICE_ROLE_KEY` is configured.
- Cold-start retrieval latency depends on geographic distance between Vercel and Supabase regions.

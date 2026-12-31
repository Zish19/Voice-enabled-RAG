# Architecture

Voice RAG runs a single Next.js application (frontend UI and Node.js API routes) backed by Groq, Jina AI, and Supabase `pgvector`. An offline Python implementation of the same pipeline remains under `python/` for local ONNX/FAISS experiments.

## Request flow

```mermaid
flowchart TD
    A[Browser UI<br/>Text, sample question, or MediaRecorder audio] --> B[POST /api/rag]
    B -->|Audio only| C[Groq Whisper<br/>whisper-large-v3-turbo]
    C --> D[Input safety & language detection]
    B -->|Text| D
    D --> E[Jina AI /v1/embeddings<br/>jina-embeddings-v3, 384-dim]
    E --> F[Supabase pgvector<br/>match_passages RPC]
    F --> G[Retrieval threshold gate]
    G --> H[Groq Chat Completions<br/>openai/gpt-oss-20b]
    H --> I[Groundedness & citation check]
    I --> J[Cited answer in query language]
    I -.-> K[Supabase query_logs<br/>service role only]
```

## Module map

| Path | Responsibility |
|---|---|
| `src/components/VoiceRagClient.tsx` | Text input, sample questions, browser `MediaRecorder` capture, answer display, sources, and recent history |
| `src/app/api/rag/route.ts` | Parses JSON or multipart form requests and delegates to `runRAGPipeline` |
| `src/app/api/health/route.ts` | Reports missing required env vars and Supabase readiness without leaking secrets |
| `src/app/api/history/route.ts` | Reads recent entries from `public.query_logs` when `SUPABASE_SERVICE_ROLE_KEY` is configured |
| `src/lib/config.ts` | Typed environment parsing with defaults and bounds checking |
| `src/lib/stt.ts` | Groq Whisper transcription with 25 MB limit, MIME preservation, and transient retry |
| `src/lib/embed.ts` | Jina AI embeddings client (`task: "retrieval.query"`, 384-dim, L2-normalized) |
| `src/lib/retrieve.ts` | Calls `public.match_passages` RPC and deduplicates returned passages |
| `src/lib/guardrails.ts` | Input safety regexes, retrieval score threshold gate, and groundedness verification |
| `src/lib/generate.ts` | Script-based language detection, Groq chat call, and strict `[Passage ID <id>]` citation extraction |
| `src/lib/supabase.ts` | Anon/publishable and service-role Supabase client helpers and query logging |
| `src/lib/pipeline.ts` | Orchestrates stages, records per-stage millisecond timings, and maps errors to HTTP statuses |

## Design decisions

### Why Supabase `pgvector` and Jina AI instead of local FAISS + ONNX on Vercel

The original Python backend loaded `torch`, `transformers`, `onnxruntime`, `faiss-cpu`, and a 54 MB Parquet file into memory. That does not fit well in Vercel serverless functions due to bundle size limits and cold starts. Moving search to Supabase `pgvector` and embeddings to Jina AI keeps the Vercel deployment pure TypeScript with small bundles.

### Asymmetric normalized 384-dim embeddings

Passages are embedded during seeding with `task: "retrieval.passage"`, and user queries are embedded at runtime with `task: "retrieval.query"`. Both use `dimensions: 384` and `normalized: true`, so cosine similarity `1 - (embedding <=> query_embedding)` in Postgres works directly with an HNSW `vector_cosine_ops` index.

### Query-language enforcement

All indexed passages are in Hindi. Without an explicit instruction in both system and user messages, LLMs often mirror the passage language when asked in English. `detectQueryLanguage` in `src/lib/generate.ts` counts whitespace-separated tokens containing Devanagari vs Latin characters (preventing Devanagari vowel marks from outweighing short Latin words) and defaults to English on ties. The detected language is placed in both the system prompt and the user prompt alongside the retrieved passages.

### Strict citation checking

Citations are extracted with `/\[?\bPassage\s+ID\s+(\d+)\b\]?/gi` and validated against the IDs actually returned by Supabase. Substring matching (`str(id) in answer`) is avoided so numbers inside prose never produce false citations. Uncited answers, `NOT_FOUND`, and out-of-set citations are refused instead of being patched with a fabricated top-passage citation.

### Reasoning model compatibility

`reasoning_effort: "low"` is only sent when `GROQ_MODEL` contains `gpt-oss` or `qwen3`, so switching to non-reasoning models avoids HTTP 400 errors. The API never falls back to returning `message.reasoning` when `message.content` is empty.

## Database schema (`supabase/migrations/0001_init.sql`)

- `public.passages`: `passage_id bigint primary key`, `content text`, `query_type text`, `embedding vector(384)`, `created_at timestamptz`. Indexed with HNSW (`vector_cosine_ops`). RLS allows public `SELECT` for `anon` and `authenticated`.
- `public.query_logs`: `id uuid`, `query_text text`, `transcript text`, `answer text`, `cited_ids bigint[]`, `refused boolean`, `error_code text`, `timings jsonb`, `created_at timestamptz`. RLS is enabled with no `anon`/`authenticated` policies, so only `service_role` reads or writes logs.
- `public.match_passages(query_embedding vector(384), match_count int)`: returns `(passage_id, content, score)` ordered by cosine distance, clamped to 1..50 rows.

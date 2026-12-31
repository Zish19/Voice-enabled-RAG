# Deployment and Operations

## Required credentials

| Variable | Where to get it | Notes |
|---|---|---|
| `GROQ_API_KEY` | https://console.groq.com/keys | Needs access to `openai/gpt-oss-20b` and `whisper-large-v3-turbo` |
| `JINA_API_KEY` | https://jina.ai/embeddings/ | Free tier offers 10M tokens (non-commercial) with no card required |
| `NEXT_PUBLIC_SUPABASE_URL` | Supabase Dashboard > Project Settings > API | Base project URL only, without `/rest/v1/` |
| `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Supabase Dashboard > Project Settings > API | Accepts `sb_publishable_...` or legacy anon JWT key |
| `SUPABASE_SERVICE_ROLE_KEY` | Supabase Dashboard > Project Settings > API | Accepts `sb_secret_...` or legacy service role key; server-only |

### Optional tuning variables

| Variable | Default | Range |
|---|---|---|
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Any Groq chat model ID |
| `GROQ_STT_MODEL` | `whisper-large-v3-turbo` | Any Groq transcription model ID |
| `EMBEDDING_MODEL` | `jina-embeddings-v3` | Must match the seeded vectors |
| `EMBEDDING_API_URL` | `https://api.jina.ai/v1/embeddings` | OpenAI-compatible embeddings endpoint |
| `RETRIEVAL_THRESHOLD` | `0.35` | `0` to `1` |
| `TOP_K` | `5` | `1` to `20` |
| `LLM_TIMEOUT_SECONDS` | `15` | `2` to `60` |
| `STT_TIMEOUT_SECONDS` | `20` | `2` to `60` |
| `EMBED_TIMEOUT_SECONDS` | `15` | `2` to `60` |
| `LLM_MAX_TOKENS` | `1024` | `64` to `4096` |

## Supabase setup

1. Create a Supabase project.
2. Open the SQL Editor and run [`supabase/migrations/0001_init.sql`](../supabase/migrations/0001_init.sql).
3. Export the 5,025 indexed passages from `data/processed/` into `data/processed/supabase_seed.jsonl` (gitignored):

```bash
yarn seed:export
```

4. Re-embed with Jina AI (`retrieval.passage`, 384-dim) and upsert into `public.passages`:

```bash
yarn seed
```

`scripts/seed-supabase.ts` batches 64 passages per request and retries with exponential backoff on HTTP 429 or 5xx responses. Seeding all 5,025 passages used 586,520 Jina tokens (~5.9% of the 10M free tier) and took about 5 minutes under free-tier rate limits.

Useful env flags for seeding:
- `SEED_BATCH_SIZE`: batch size (8..100, default `64`)
- `SEED_OFFSET`: skip the first N rows
- `SEED_MAX_ROWS`: cap total uploaded rows
- `--use-file-embeddings`: upload precomputed `paraphrase-multilingual-MiniLM-L12-v2` vectors instead of calling Jina AI

## Vercel deployment

1. Complete Supabase setup and confirm `public.passages` has 5,025 rows.
2. Import the GitHub repository into Vercel. `vercel.json` configures:
   - `framework`: `nextjs`
   - `installCommand`: `yarn install --frozen-lockfile`
   - `buildCommand`: `yarn build`
   - `maxDuration`: `30` seconds for `src/app/api/rag/route.ts`
3. Add the 5 required environment variables in Vercel Project Settings. Make sure `EMBEDDING_MODEL` is either unset or set to `jina-embeddings-v3`, and remove any leftover `HF_TOKEN` variable.
4. Set the Vercel Function Region close to your Supabase project region to minimize retrieval latency.
5. Deploy and open `/api/health` to confirm `"status": "ok"` and `"embedding_model": "jina-embeddings-v3"`.
6. Test one typed English query, one typed Hindi query, and one `Record` voice query over HTTPS.

## Key hygiene

- `.gitignore` excludes `.env`, `.env.*` (except `.env.example`), `*.pem`, `*.key`, and `data/processed/supabase_seed.jsonl`.
- If API keys are ever pasted into logs, chat, or issue trackers, rotate them in Groq, Jina AI, and Supabase and update Vercel environment variables before redeploying.

## Optional local Python API

The headless FastAPI backend remains in `python/` for local ONNX + FAISS runs:

```bash
pip install -r python/requirements.txt
python scripts/export_onnx.py
python python/run.py
```

By default it listens on `PORT=7860` and allows CORS from `CORS_ORIGINS=http://localhost:3000`.

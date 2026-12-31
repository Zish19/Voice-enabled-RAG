# Voice RAG (MSMARCO-XI)

Voice and text RAG over 5,025 indexed Hindi passages from [`ai4bharat/MSMARCO-XI`](https://huggingface.co/datasets/ai4bharat/MSMARCO-XI). Ask in English or Hindi (typed or recorded); the app retrieves relevant passages from Supabase `pgvector`, checks confidence and citations, and answers in the language of the query.

## Tech stack

- Next.js 15, React 19, TypeScript, Tailwind CSS v4, Yarn
- Groq `whisper-large-v3-turbo` (STT) and `openai/gpt-oss-20b` (generation)
- Jina AI `jina-embeddings-v3` (384-dim normalized embeddings)
- Supabase Postgres + `pgvector` (HNSW cosine index, optional `query_logs`)
- Vercel for hosting

## Local setup

1. Install dependencies:

```bash
yarn install --frozen-lockfile
```

2. Create `.env.local` from `.env.example` and fill in:

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Yes | Whisper STT and LLM generation |
| `JINA_API_KEY` | Yes | 384-dim query and passage embeddings |
| `NEXT_PUBLIC_SUPABASE_URL` | Yes | Supabase base URL (without `/rest/v1/`) |
| `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Yes | Public read access to `passages` (`sb_publishable_...` or anon key) |
| `SUPABASE_SERVICE_ROLE_KEY` | Recommended | Seeding and `query_logs` history (`sb_secret_...` or service role key) |

3. Run [`supabase/migrations/0001_init.sql`](supabase/migrations/0001_init.sql) in the Supabase SQL Editor.
4. Export and seed the passages (requires Python with `polars` and `numpy` for export only):

```bash
yarn seed:export
yarn seed
```

5. Start the dev server:

```bash
yarn dev
```

Open `http://localhost:3000`.

## Checks

```bash
yarn typecheck
yarn lint
yarn test
yarn build
yarn test:py
yarn style
```

## Deploy to Vercel

1. Complete the Supabase migration and `yarn seed`.
2. Import this repo into Vercel (`vercel.json` sets Yarn install/build and a 30s timeout for `/api/rag`).
3. Add the 5 environment variables above in Project Settings.
4. Deploy and check `/api/health` for `"status": "ok"`.

## Documentation

- [Architecture](docs/architecture.md): pipeline flow, language routing, schema, and design choices
- [API reference](docs/api.md): `/api/health`, `/api/rag`, `/api/history`, and error codes
- [Deployment](docs/deployment.md): Supabase setup, seeding, Vercel config, and offline Python API
- [Evaluation](docs/evaluation.md): guardrails, offline benchmarks, live timings, and limitations

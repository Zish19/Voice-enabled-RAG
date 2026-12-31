# API Reference

All endpoints run in the Node.js runtime (`dynamic = "force-dynamic"`).

## `GET /api/health`

Checks environment readiness and reports active model names without exposing secret values.

Response (`200 OK`):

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

When required environment variables are missing, `status` is `"degraded"` and `missing` lists their names.

## `POST /api/rag`

Runs the voice or text RAG pipeline.

### Request formats

1. JSON (`Content-Type: application/json`):

```json
{
  "query_text": "What do food scientists use to study food?",
  "top_k": 5
}
```

- `query_text`: required, trimmed length 1..2000.
- `top_k`: optional integer 1..20 (defaults to `TOP_K` env var, `5`).

2. Form (`multipart/form-data` or `application/x-www-form-urlencoded`):

- `audio`: optional audio file (max 25 MB; skipped when `query_text` is also non-empty).
- `query_text`: optional text query.
- `top_k`: optional integer 1..20.

### Response shape

```json
{
  "answer": "[Passage ID 183250] Food scientists use chemistry, biology, and other sciences to study the fundamental components of food.",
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

For voice requests, `transcript` contains the Whisper transcription and `timings.stt` is included.

### Error codes

| `error` | Typical HTTP status | `refused` | Meaning |
|---|---:|---|---|
| `NO_QUERY` | 400 | `true` | Empty or missing query / invalid JSON |
| `GUARDRAIL_REFUSED` | 200 | `true` | Input safety trigger, low retrieval score (`< RETRIEVAL_THRESHOLD`), or `NOT_FOUND` from LLM |
| `UNGROUNDED_ANSWER` | 200 | `true` | Empty answer, missing citation, or invalid cited passage ID |
| `RETRIEVAL_EMPTY` | 200 / 400 / 502 | `false` | Empty `passages` table, embedding dimension mismatch, or Supabase RPC error |
| `STT_FAIL` | 400 / 413 / 422 / 502 / 504 | `false` | Empty file, file over 25 MB, blank transcript, or Groq Whisper error/timeout |
| `EMBED_FAIL` | 400 / 502 / 504 | `false` | Jina AI HTTP error, timeout, or invalid vector shape/dimension |
| `LLM_TIMEOUT` | 504 | `false` | Groq chat completion timed out |
| `LLM_ERROR` | 502 | `false` | Groq chat completion HTTP error or empty content |
| `CONFIG_ERROR` | 500 | `false` | Missing required server environment variable |
| `SYSTEM_ERROR` | 500 | `false` | Unexpected unhandled error |

Unsupported `Content-Type` returns HTTP `415`.

## `GET /api/history`

Query parameter: `limit` (optional integer, clamped to 1..25, default `10`).

Response (`200 OK`):

```json
{
  "entries": [
    {
      "id": "uuid",
      "query_text": "What do food scientists use to study food?",
      "transcript": null,
      "answer": "[Passage ID 183250] ...",
      "cited_ids": [183250],
      "refused": false,
      "error_code": null,
      "timings": { "embed": 267, "retrieve": 1170, "generate": 391, "total": 1828 },
      "created_at": "2026-12-31T11:40:00.000Z"
    }
  ]
}
```

Returns `{ "entries": [] }` when `SUPABASE_SERVICE_ROLE_KEY` is not set.

## Quick curl examples

```bash
curl http://localhost:3000/api/health

curl -X POST http://localhost:3000/api/rag \
  -H "Content-Type: application/json" \
  -d '{"query_text":"What are the symptoms of Meniere'\''s disease?"}'

curl -X POST http://localhost:3000/api/rag \
  -F "audio=@sample.webm"
```

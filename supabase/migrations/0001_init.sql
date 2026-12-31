-- Enable pgvector extension for 384-dimensional multilingual embeddings.
create extension if not exists vector;

-- Indexed passages from ai4bharat/MSMARCO-XI (Hindi subset, 5,025 passages).
create table if not exists public.passages (
  passage_id bigint primary key,
  content text not null,
  query_type text,
  embedding vector(384) not null,
  created_at timestamptz not null default now()
);

-- HNSW cosine index for low-latency approximate nearest neighbor search.
create index if not exists passages_embedding_hnsw_idx
  on public.passages
  using hnsw (embedding vector_cosine_ops);

-- Optional server-side query log table (written and read only via service_role).
create table if not exists public.query_logs (
  id uuid primary key default gen_random_uuid(),
  query_text text not null,
  transcript text,
  answer text not null,
  cited_ids bigint[] not null default '{}',
  refused boolean not null default false,
  error_code text,
  timings jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);

create index if not exists query_logs_created_at_idx
  on public.query_logs (created_at desc);

-- Vector similarity search RPC.
-- Embeddings are L2-normalized, so cosine similarity (1 - <=>) matches FAISS FlatIP.
create or replace function public.match_passages(
  query_embedding vector(384),
  match_count int default 5
)
returns table (
  passage_id bigint,
  content text,
  score double precision
)
language sql
stable
security invoker
as $$
  select
    p.passage_id,
    p.content,
    1 - (p.embedding <=> query_embedding) as score
  from public.passages p
  order by p.embedding <=> query_embedding
  limit greatest(1, least(match_count, 50));
$$;

-- Row Level Security
alter table public.passages enable row level security;
alter table public.query_logs enable row level security;

-- Public read-only access to indexed corpus passages.
drop policy if exists "passages_select_public" on public.passages;
create policy "passages_select_public"
  on public.passages
  for select
  to anon, authenticated
  using (true);

-- No anon/authenticated policies on query_logs: only service_role reads/writes logs.

grant usage on schema public to anon, authenticated, service_role;
grant select on public.passages to anon, authenticated, service_role;
grant all on public.passages to service_role;
grant all on public.query_logs to service_role;
grant execute on function public.match_passages(vector(384), int) to anon, authenticated, service_role;

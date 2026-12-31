import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import type { AppConfig } from "@/lib/config";
import type { HistoryEntry, Passage, RAGTimings } from "@/lib/schemas";

export function createReadClient(config: AppConfig): SupabaseClient | null {
  const key = config.supabaseServiceRoleKey || config.supabaseAnonKey;
  if (!config.supabaseUrl || !key) return null;
  return createClient(config.supabaseUrl, key, {
    auth: { persistSession: false, autoRefreshToken: false },
  });
}

export function createAdminClient(config: AppConfig): SupabaseClient | null {
  if (!config.supabaseUrl || !config.supabaseServiceRoleKey) return null;
  return createClient(config.supabaseUrl, config.supabaseServiceRoleKey, {
    auth: { persistSession: false, autoRefreshToken: false },
  });
}

interface LogPayload {
  queryText: string;
  transcript: string | null;
  answer: string;
  citedIds: number[];
  refused: boolean;
  errorCode: string | null;
  timings: RAGTimings;
}

export async function logQuery(config: AppConfig, payload: LogPayload): Promise<void> {
  const client = createAdminClient(config);
  if (!client) return;

  const { error } = await client.from("query_logs").insert({
    query_text: payload.queryText.slice(0, 2000),
    transcript: payload.transcript ? payload.transcript.slice(0, 2000) : null,
    answer: payload.answer.slice(0, 4000),
    cited_ids: payload.citedIds,
    refused: payload.refused,
    error_code: payload.errorCode,
    timings: payload.timings,
  });

  if (error) {
    console.warn("Failed to write query_logs entry:", error.message);
  }
}

export async function fetchRecentHistory(
  config: AppConfig,
  limit = 10,
): Promise<HistoryEntry[]> {
  const client = createAdminClient(config);
  if (!client) return [];

  const { data, error } = await client
    .from("query_logs")
    .select("id, query_text, transcript, answer, cited_ids, refused, error_code, timings, created_at")
    .order("created_at", { ascending: false })
    .limit(Math.max(1, Math.min(25, limit)));

  if (error || !data) {
    console.warn("Failed to read query_logs:", error?.message);
    return [];
  }

  return data.map((row) => ({
    id: String(row.id),
    query_text: String(row.query_text),
    transcript: row.transcript ? String(row.transcript) : null,
    answer: String(row.answer),
    cited_ids: Array.isArray(row.cited_ids) ? row.cited_ids.map(Number) : [],
    refused: Boolean(row.refused),
    error_code: row.error_code ? String(row.error_code) : null,
    timings: (row.timings && typeof row.timings === "object" ? row.timings : {}) as Partial<RAGTimings>,
    created_at: String(row.created_at),
  }));
}

export interface MatchPassageRow {
  passage_id: number | string;
  content: string;
  score: number | string;
}

export function normalizePassageRows(rows: MatchPassageRow[], topK: number): Passage[] {
  const seen = new Set<number>();
  const passages: Passage[] = [];

  for (const row of rows) {
    const pid = Number(row.passage_id);
    const score = Number(row.score);
    if (!Number.isInteger(pid) || pid <= 0 || !Number.isFinite(score) || seen.has(pid)) {
      continue;
    }
    seen.add(pid);
    passages.push({
      passage_id: pid,
      content: String(row.content),
      score,
    });
    if (passages.length >= topK) break;
  }

  return passages;
}

import { z } from "zod";

export const PassageSchema = z.object({
  passage_id: z.number().int().positive(),
  content: z.string(),
  score: z.number(),
});

export type Passage = z.infer<typeof PassageSchema>;

export const JsonRagRequestSchema = z.object({
  query_text: z.string().trim().min(1, "Query text cannot be empty.").max(2000),
  top_k: z.number().int().min(1).max(20).optional(),
});

export interface RAGTimings {
  stt?: number;
  embed?: number;
  safety?: number;
  retrieve?: number;
  generate?: number;
  total: number;
}

export interface RAGResponse {
  answer: string;
  transcript: string | null;
  passages: Passage[];
  cited_ids: number[];
  refused: boolean;
  error: string | null;
  timings: RAGTimings;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  missing: string[];
  model: string;
  embedding_model: string;
  stt_model: string;
  supabase_configured: boolean;
  history_enabled: boolean;
}

export interface HistoryEntry {
  id: string;
  query_text: string;
  transcript: string | null;
  answer: string;
  cited_ids: number[];
  refused: boolean;
  error_code: string | null;
  timings: Partial<RAGTimings>;
  created_at: string;
}

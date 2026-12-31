import type { AppConfig } from "@/lib/config";
import { EXPECTED_EMBEDDING_DIM } from "@/lib/embed";
import { ErrorType, RAGError } from "@/lib/errors";
import type { Passage } from "@/lib/schemas";
import { createReadClient, normalizePassageRows, type MatchPassageRow } from "@/lib/supabase";

export async function retrievePassages(
  queryEmbedding: number[],
  topK: number,
  config: AppConfig,
): Promise<Passage[]> {
  if (queryEmbedding.length !== EXPECTED_EMBEDDING_DIM) {
    throw new RAGError(
      ErrorType.RETRIEVAL_EMPTY,
      `Embedding dimension mismatch: expected ${EXPECTED_EMBEDDING_DIM}, got ${queryEmbedding.length}.`,
      400,
    );
  }

  const client = createReadClient(config);
  if (!client) {
    throw new RAGError(
      ErrorType.CONFIG_ERROR,
      "Supabase URL and key are not configured.",
      500,
    );
  }

  const vectorLiteral = `[${queryEmbedding.join(",")}]`;
  const { data, error } = await client.rpc("match_passages", {
    query_embedding: vectorLiteral,
    match_count: Math.max(1, Math.min(20, topK)),
  });

  if (error) {
    throw new RAGError(
      ErrorType.RETRIEVAL_EMPTY,
      `Supabase retrieval failed: ${error.message}`,
      502,
    );
  }

  const rows = Array.isArray(data) ? (data as MatchPassageRow[]) : [];
  const passages = normalizePassageRows(rows, topK);

  if (passages.length === 0) {
    throw new RAGError(
      ErrorType.RETRIEVAL_EMPTY,
      "No passages returned from Supabase. Confirm the passages table is seeded.",
      200,
    );
  }

  return passages;
}

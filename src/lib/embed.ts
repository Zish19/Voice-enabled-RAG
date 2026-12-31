import type { AppConfig } from "@/lib/config";
import { ErrorType, RAGError, isRetryableStatus, isTimeoutError, sleep } from "@/lib/errors";

export const EXPECTED_EMBEDDING_DIM = 384;

function isNumberArray(value: unknown): value is number[] {
  return Array.isArray(value) && value.every((n) => typeof n === "number" && Number.isFinite(n));
}

export function normalizeVector(vector: number[]): number[] {
  let sumSq = 0;
  for (const v of vector) {
    if (!Number.isFinite(v)) {
      throw new RAGError(ErrorType.EMBED_FAIL, "Embedding contains non-finite values.", 502);
    }
    sumSq += v * v;
  }
  const norm = Math.max(Math.sqrt(sumSq), 1e-9);
  return vector.map((v) => v / norm);
}

interface OpenAIEmbeddingPayload {
  data?: Array<{
    embedding?: unknown;
    index?: number;
  }>;
}

/**
 * Parses OpenAI-compatible embeddings API responses (such as Jina AI /v1/embeddings)
 * into a single L2-normalized 384-dim vector.
 */
export function parseEmbeddingsOutput(payload: unknown): number[] {
  const first = (payload as OpenAIEmbeddingPayload | null)?.data?.[0]?.embedding;
  if (!isNumberArray(first)) {
    throw new RAGError(
      ErrorType.EMBED_FAIL,
      "Unexpected embedding response format from provider.",
      502,
    );
  }
  if (first.length !== EXPECTED_EMBEDDING_DIM) {
    throw new RAGError(
      ErrorType.EMBED_FAIL,
      `Embedding dimension mismatch: expected ${EXPECTED_EMBEDDING_DIM}, got ${first.length}.`,
      502,
    );
  }
  return normalizeVector(first);
}

export async function embedQuery(text: string, config: AppConfig): Promise<number[]> {
  const cleaned = text.trim();
  if (!cleaned) {
    throw new RAGError(ErrorType.EMBED_FAIL, "Cannot embed empty query.", 400);
  }
  if (!config.jinaApiKey) {
    throw new RAGError(ErrorType.CONFIG_ERROR, "JINA_API_KEY is not configured.", 500);
  }

  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const response = await fetch(config.embeddingApiUrl, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${config.jinaApiKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: config.embeddingModel,
          task: "retrieval.query",
          dimensions: EXPECTED_EMBEDDING_DIM,
          normalized: true,
          input: [cleaned],
        }),
        signal: AbortSignal.timeout(config.embedTimeoutMs),
      });

      if (isRetryableStatus(response.status) && attempt === 0) {
        await sleep(350);
        continue;
      }

      if (!response.ok) {
        const body = (await response.text()).slice(0, 240);
        throw new RAGError(
          ErrorType.EMBED_FAIL,
          `Embedding HTTP ${response.status}: ${body}`,
          502,
        );
      }

      const payload: unknown = await response.json();
      return parseEmbeddingsOutput(payload);
    } catch (err: unknown) {
      if (err instanceof RAGError) throw err;
      if (isTimeoutError(err)) {
        if (attempt === 0) {
          await sleep(350);
          continue;
        }
        throw new RAGError(ErrorType.EMBED_FAIL, "Embedding request timed out.", 504);
      }
      const message = err instanceof Error ? err.message : String(err);
      throw new RAGError(ErrorType.EMBED_FAIL, `Embedding failed: ${message}`, 502);
    }
  }

  throw new RAGError(ErrorType.EMBED_FAIL, "Embedding failed after retry.", 502);
}

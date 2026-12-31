import type { AppConfig } from "@/lib/config";
import { ErrorType, RAGError, isRetryableStatus, isTimeoutError, sleep } from "@/lib/errors";

export const EXPECTED_EMBEDDING_DIM = 384;

function isNumberArray(value: unknown): value is number[] {
  return Array.isArray(value) && value.every((n) => typeof n === "number" && Number.isFinite(n));
}

function meanPool(matrix: number[][]): number[] {
  if (matrix.length === 0) {
    throw new RAGError(ErrorType.EMBED_FAIL, "Empty token embedding matrix.", 502);
  }
  const dim = matrix[0].length;
  if (dim === 0) {
    throw new RAGError(ErrorType.EMBED_FAIL, "Zero-width embedding vector.", 502);
  }
  const pooled = new Array<number>(dim).fill(0);
  for (const row of matrix) {
    if (row.length !== dim) {
      throw new RAGError(ErrorType.EMBED_FAIL, "Inconsistent embedding row dimensions.", 502);
    }
    for (let i = 0; i < dim; i++) {
      pooled[i] += row[i];
    }
  }
  for (let i = 0; i < dim; i++) {
    pooled[i] /= matrix.length;
  }
  return pooled;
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

/**
 * Parses 1D [dim], 2D [seq, dim], or 3D [1, seq, dim] feature-extraction responses
 * into a single L2-normalized embedding vector.
 */
export function parseFeatureExtractionOutput(payload: unknown): number[] {
  let rawVector: number[];

  if (isNumberArray(payload)) {
    rawVector = payload;
  } else if (Array.isArray(payload) && payload.length > 0 && isNumberArray(payload[0])) {
    const matrix = payload as number[][];
    rawVector = matrix.length === 1 ? matrix[0] : meanPool(matrix);
  } else if (
    Array.isArray(payload) &&
    payload.length > 0 &&
    Array.isArray(payload[0]) &&
    (payload[0] as unknown[]).length > 0 &&
    isNumberArray((payload[0] as unknown[])[0])
  ) {
    rawVector = meanPool(payload[0] as number[][]);
  } else {
    throw new RAGError(
      ErrorType.EMBED_FAIL,
      "Unexpected embedding response format from provider.",
      502,
    );
  }

  if (rawVector.length !== EXPECTED_EMBEDDING_DIM) {
    throw new RAGError(
      ErrorType.EMBED_FAIL,
      `Embedding dimension mismatch: expected ${EXPECTED_EMBEDDING_DIM}, got ${rawVector.length}.`,
      502,
    );
  }

  return normalizeVector(rawVector);
}

export async function embedQuery(text: string, config: AppConfig): Promise<number[]> {
  const cleaned = text.trim();
  if (!cleaned) {
    throw new RAGError(ErrorType.EMBED_FAIL, "Cannot embed empty query.", 400);
  }
  if (!config.hfToken) {
    throw new RAGError(ErrorType.CONFIG_ERROR, "HF_TOKEN is not configured.", 500);
  }

  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const response = await fetch(config.embeddingApiUrl, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${config.hfToken}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          inputs: cleaned,
          options: { wait_for_model: true },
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
      return parseFeatureExtractionOutput(payload);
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

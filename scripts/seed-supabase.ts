import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { createClient } from "@supabase/supabase-js";

const EXPECTED_DIM = 384;

interface SeedRecord {
  passage_id: number;
  content: string;
  query_type: string | null;
  embedding?: number[];
}

interface JinaEmbeddingResponse {
  data: Array<{ index: number; embedding: number[] }>;
  usage?: { total_tokens?: number };
}

function loadDotEnv(): void {
  for (const filename of [".env.local", ".env"]) {
    const filePath = path.resolve(process.cwd(), filename);
    if (!fs.existsSync(filePath)) continue;
    const lines = fs.readFileSync(filePath, "utf-8").split(/\r?\n/);
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line || line.startsWith("#")) continue;
      const eq = line.indexOf("=");
      if (eq === -1) continue;
      const key = line.slice(0, eq).trim();
      let value = line.slice(eq + 1).trim();
      if (
        (value.startsWith("\"") && value.endsWith("\"")) ||
        (value.startsWith("'") && value.endsWith("'"))
      ) {
        value = value.slice(1, -1);
      }
      if (!process.env[key]) {
        process.env[key] = value;
      }
    }
  }
}

function normalize(vec: number[]): number[] {
  let sumSq = 0;
  for (const v of vec) sumSq += v * v;
  const norm = Math.max(Math.sqrt(sumSq), 1e-9);
  return vec.map((v) => v / norm);
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function embedBatchJina(
  texts: string[],
  apiKey: string,
  model: string,
  apiUrl: string,
): Promise<{ vectors: number[][]; tokens: number }> {
  for (let attempt = 0; attempt < 5; attempt++) {
    const response = await fetch(apiUrl, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model,
        task: "retrieval.passage",
        dimensions: EXPECTED_DIM,
        normalized: true,
        input: texts,
      }),
      signal: AbortSignal.timeout(60000),
    });

    if (response.status === 429 || response.status >= 500) {
      const waitMs = Math.min(30000, 1500 * 2 ** attempt);
      console.warn(`Jina HTTP ${response.status}, retrying in ${waitMs}ms...`);
      await sleep(waitMs);
      continue;
    }

    if (!response.ok) {
      const body = (await response.text()).slice(0, 300);
      throw new Error(`Jina HTTP ${response.status}: ${body}`);
    }

    const payload = (await response.json()) as JinaEmbeddingResponse;
    if (!Array.isArray(payload.data) || payload.data.length !== texts.length) {
      throw new Error(
        `Unexpected Jina batch length: got ${payload.data?.length}, expected ${texts.length}.`,
      );
    }

    const ordered = [...payload.data].sort((a, b) => a.index - b.index);
    const vectors = ordered.map((item) => {
      if (item.embedding.length !== EXPECTED_DIM) {
        throw new Error(`Expected ${EXPECTED_DIM} dims, got ${item.embedding.length}.`);
      }
      return normalize(item.embedding);
    });

    return {
      vectors,
      tokens: payload.usage?.total_tokens ?? 0,
    };
  }

  throw new Error("Jina embedding batch failed after retries.");
}

async function main(): Promise<void> {
  loadDotEnv();

  const useFileEmbeddings = process.argv.includes("--use-file-embeddings");
  const supabaseUrl = process.env.NEXT_PUBLIC_SUPABASE_URL || process.env.SUPABASE_URL;
  const serviceKey = process.env.SUPABASE_SERVICE_ROLE_KEY;
  if (!supabaseUrl || !serviceKey) {
    throw new Error(
      "Missing NEXT_PUBLIC_SUPABASE_URL (or SUPABASE_URL) or SUPABASE_SERVICE_ROLE_KEY.",
    );
  }

  const jinaApiKey = process.env.JINA_API_KEY?.trim() || "";
  const embeddingModel = process.env.EMBEDDING_MODEL?.trim() || "jina-embeddings-v3";
  const embeddingApiUrl =
    process.env.EMBEDDING_API_URL?.trim() || "https://api.jina.ai/v1/embeddings";

  if (!useFileEmbeddings && !jinaApiKey) {
    throw new Error("Missing JINA_API_KEY. Pass --use-file-embeddings to upload precomputed vectors.");
  }

  const seedPath = path.resolve(
    process.cwd(),
    process.env.SEED_FILE || "data/processed/supabase_seed.jsonl",
  );
  if (!fs.existsSync(seedPath)) {
    throw new Error(`Seed file not found at ${seedPath}. Run 'yarn seed:export' first.`);
  }

  const batchSize = Math.max(8, Math.min(100, Number(process.env.SEED_BATCH_SIZE || 64)));
  const maxRows = Number(process.env.SEED_MAX_ROWS || 0);
  const startOffset = Math.max(0, Number(process.env.SEED_OFFSET || 0));

  const supabase = createClient(supabaseUrl, serviceKey, {
    auth: { persistSession: false, autoRefreshToken: false },
  });

  const stream = fs.createReadStream(seedPath, { encoding: "utf-8" });
  const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });

  let batch: SeedRecord[] = [];
  let seen = 0;
  let uploaded = 0;
  let totalTokens = 0;

  async function flush(): Promise<void> {
    if (batch.length === 0) return;
    let vectors: number[][];

    if (useFileEmbeddings) {
      vectors = batch.map((item) => {
        if (!item.embedding || item.embedding.length !== EXPECTED_DIM) {
          throw new Error(
            `Passage ${item.passage_id} missing valid ${EXPECTED_DIM}-dim file embedding.`,
          );
        }
        return item.embedding;
      });
    } else {
      const embedded = await embedBatchJina(
        batch.map((item) => item.content),
        jinaApiKey,
        embeddingModel,
        embeddingApiUrl,
      );
      vectors = embedded.vectors;
      totalTokens += embedded.tokens;
    }

    const rows = batch.map((item, idx) => ({
      passage_id: item.passage_id,
      content: item.content,
      query_type: item.query_type,
      embedding: `[${vectors[idx].join(",")}]`,
    }));

    const { error } = await supabase
      .from("passages")
      .upsert(rows, { onConflict: "passage_id" });

    if (error) {
      throw new Error(`Upsert failed at row ${uploaded}: ${error.message}`);
    }

    uploaded += rows.length;
    console.log(
      `Uploaded ${uploaded} passages${useFileEmbeddings ? "" : ` (${totalTokens} tokens used)`}...`,
    );
    batch = [];
  }

  for await (const rawLine of rl) {
    const line = rawLine.trim();
    if (!line) continue;
    if (seen < startOffset) {
      seen++;
      continue;
    }
    if (maxRows > 0 && uploaded + batch.length >= maxRows) {
      break;
    }
    const parsed = JSON.parse(line) as SeedRecord;
    batch.push(parsed);
    seen++;
    if (batch.length >= batchSize) {
      await flush();
    }
  }

  await flush();
  console.log(
    `Done. Seeded ${uploaded} passages into public.passages${useFileEmbeddings ? "" : ` (${totalTokens} total Jina tokens)`}.`,
  );
}

main().catch((err: unknown) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});

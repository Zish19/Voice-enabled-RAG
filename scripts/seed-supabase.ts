import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { createClient } from "@supabase/supabase-js";

interface SeedRecord {
  passage_id: number;
  content: string;
  query_type: string | null;
  embedding: number[];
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

async function main(): Promise<void> {
  loadDotEnv();

  const supabaseUrl = process.env.NEXT_PUBLIC_SUPABASE_URL || process.env.SUPABASE_URL;
  const serviceKey = process.env.SUPABASE_SERVICE_ROLE_KEY;
  if (!supabaseUrl || !serviceKey) {
    throw new Error(
      "Missing NEXT_PUBLIC_SUPABASE_URL (or SUPABASE_URL) or SUPABASE_SERVICE_ROLE_KEY.",
    );
  }

  const seedPath = path.resolve(
    process.cwd(),
    process.env.SEED_FILE || "data/processed/supabase_seed.jsonl",
  );
  if (!fs.existsSync(seedPath)) {
    throw new Error(
      `Seed file not found at ${seedPath}. Run 'yarn seed:export' first.`,
    );
  }

  const batchSize = Math.max(10, Math.min(250, Number(process.env.SEED_BATCH_SIZE || 100)));
  const supabase = createClient(supabaseUrl, serviceKey, {
    auth: { persistSession: false, autoRefreshToken: false },
  });

  const stream = fs.createReadStream(seedPath, { encoding: "utf-8" });
  const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });

  let batch: SeedRecord[] = [];
  let total = 0;

  async function flush(): Promise<void> {
    if (batch.length === 0) return;
    const rows = batch.map((item) => ({
      passage_id: item.passage_id,
      content: item.content,
      query_type: item.query_type,
      embedding: `[${item.embedding.join(",")}]`,
    }));

    const { error } = await supabase
      .from("passages")
      .upsert(rows, { onConflict: "passage_id" });

    if (error) {
      throw new Error(`Upsert failed at row ${total}: ${error.message}`);
    }

    total += rows.length;
    console.log(`Uploaded ${total} passages...`);
    batch = [];
  }

  for await (const rawLine of rl) {
    const line = rawLine.trim();
    if (!line) continue;
    const parsed = JSON.parse(line) as SeedRecord;
    if (parsed.embedding.length !== 384) {
      throw new Error(
        `Passage ${parsed.passage_id} has ${parsed.embedding.length} dims; expected 384.`,
      );
    }
    batch.push(parsed);
    if (batch.length >= batchSize) {
      await flush();
    }
  }

  await flush();
  console.log(`Done. Seeded ${total} passages into public.passages.`);
}

main().catch((err: unknown) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});

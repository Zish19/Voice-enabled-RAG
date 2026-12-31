export interface AppConfig {
  groqApiKey: string;
  groqBaseUrl: string;
  groqSttUrl: string;
  groqModel: string;
  groqSttModel: string;
  hfToken: string;
  embeddingModel: string;
  embeddingApiUrl: string;
  supabaseUrl: string;
  supabaseAnonKey: string;
  supabaseServiceRoleKey: string;
  retrievalThreshold: number;
  topK: number;
  llmTimeoutMs: number;
  sttTimeoutMs: number;
  embedTimeoutMs: number;
  llmMaxTokens: number;
}

function parseNumber(raw: string | undefined, fallback: number, min: number, max: number): number {
  if (!raw) return fallback;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || parsed < min || parsed > max) {
    return fallback;
  }
  return parsed;
}

export function getConfig(): AppConfig {
  const embeddingModel =
    process.env.EMBEDDING_MODEL?.trim() ||
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2";

  const defaultEmbedUrl = `https://router.huggingface.co/hf-inference/models/${embeddingModel}/pipeline/feature-extraction`;

  return {
    groqApiKey: process.env.GROQ_API_KEY?.trim() || "",
    groqBaseUrl:
      process.env.GROQ_BASE_URL?.trim() || "https://api.groq.com/openai/v1/chat/completions",
    groqSttUrl:
      process.env.GROQ_STT_URL?.trim() || "https://api.groq.com/openai/v1/audio/transcriptions",
    groqModel:
      process.env.GROQ_MODEL?.trim() || process.env.LLM_MODEL?.trim() || "openai/gpt-oss-20b",
    groqSttModel: process.env.GROQ_STT_MODEL?.trim() || "whisper-large-v3-turbo",
    hfToken: process.env.HF_TOKEN?.trim() || "",
    embeddingModel,
    embeddingApiUrl: process.env.EMBEDDING_API_URL?.trim() || defaultEmbedUrl,
    supabaseUrl:
      process.env.NEXT_PUBLIC_SUPABASE_URL?.trim() || process.env.SUPABASE_URL?.trim() || "",
    supabaseAnonKey:
      process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY?.trim() ||
      process.env.SUPABASE_ANON_KEY?.trim() ||
      "",
    supabaseServiceRoleKey: process.env.SUPABASE_SERVICE_ROLE_KEY?.trim() || "",
    retrievalThreshold: parseNumber(process.env.RETRIEVAL_THRESHOLD, 0.35, 0, 1),
    topK: Math.round(parseNumber(process.env.TOP_K, 5, 1, 20)),
    llmTimeoutMs: Math.round(parseNumber(process.env.LLM_TIMEOUT_SECONDS, 15, 2, 60) * 1000),
    sttTimeoutMs: Math.round(parseNumber(process.env.STT_TIMEOUT_SECONDS, 20, 2, 60) * 1000),
    embedTimeoutMs: Math.round(parseNumber(process.env.EMBED_TIMEOUT_SECONDS, 15, 2, 60) * 1000),
    llmMaxTokens: Math.round(parseNumber(process.env.LLM_MAX_TOKENS, 1024, 64, 4096)),
  };
}

export function getMissingEnvKeys(config: AppConfig = getConfig()): string[] {
  const missing: string[] = [];
  if (!config.groqApiKey) missing.push("GROQ_API_KEY");
  if (!config.hfToken) missing.push("HF_TOKEN");
  if (!config.supabaseUrl) missing.push("NEXT_PUBLIC_SUPABASE_URL");
  if (!config.supabaseAnonKey && !config.supabaseServiceRoleKey) {
    missing.push("NEXT_PUBLIC_SUPABASE_ANON_KEY");
  }
  return missing;
}

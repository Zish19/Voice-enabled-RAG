import { NextResponse } from "next/server";
import { getConfig, getMissingEnvKeys } from "@/lib/config";
import type { HealthResponse } from "@/lib/schemas";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  const config = getConfig();
  const missing = getMissingEnvKeys(config);

  const body: HealthResponse = {
    status: missing.length === 0 ? "ok" : "degraded",
    missing,
    model: config.groqModel,
    embedding_model: config.embeddingModel,
    stt_model: config.groqSttModel,
    supabase_configured: Boolean(
      config.supabaseUrl && (config.supabaseAnonKey || config.supabaseServiceRoleKey),
    ),
    history_enabled: Boolean(config.supabaseUrl && config.supabaseServiceRoleKey),
  };

  return NextResponse.json(body, { status: 200 });
}

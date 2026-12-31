import { NextResponse } from "next/server";
import { getConfig } from "@/lib/config";
import { fetchRecentHistory } from "@/lib/supabase";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  const config = getConfig();
  const url = new URL(request.url);
  const rawLimit = Number(url.searchParams.get("limit") || "10");
  const limit = Number.isFinite(rawLimit) ? Math.max(1, Math.min(25, Math.round(rawLimit))) : 10;

  const entries = await fetchRecentHistory(config, limit);
  return NextResponse.json({ entries }, { status: 200 });
}

import { NextResponse } from "next/server";
import { ErrorType } from "@/lib/errors";
import { runRAGPipeline } from "@/lib/pipeline";
import { JsonRagRequestSchema } from "@/lib/schemas";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const contentType = request.headers.get("content-type") || "";

  let audioFile: File | null = null;
  let queryText: string | null = null;
  let topK: number | undefined;

  try {
    if (contentType.includes("application/json")) {
      const raw: unknown = await request.json();
      const parsed = JsonRagRequestSchema.safeParse(raw);
      if (!parsed.success) {
        return NextResponse.json(
          {
            answer: parsed.error.issues[0]?.message || "Invalid JSON request body.",
            transcript: null,
            passages: [],
            cited_ids: [],
            refused: true,
            error: ErrorType.NO_QUERY,
            timings: { total: 0 },
          },
          { status: 400 },
        );
      }
      queryText = parsed.data.query_text;
      topK = parsed.data.top_k;
    } else if (
      contentType.includes("multipart/form-data") ||
      contentType.includes("application/x-www-form-urlencoded")
    ) {
      const form = await request.formData();
      const rawText = form.get("query_text");
      if (typeof rawText === "string") {
        queryText = rawText;
      }
      const rawAudio = form.get("audio");
      if (rawAudio instanceof File && rawAudio.size > 0) {
        audioFile = rawAudio;
      }
      const rawTopK = form.get("top_k");
      if (typeof rawTopK === "string" && rawTopK.trim()) {
        const parsedTopK = Number(rawTopK);
        if (Number.isInteger(parsedTopK) && parsedTopK >= 1 && parsedTopK <= 20) {
          topK = parsedTopK;
        }
      }
    } else {
      return NextResponse.json(
        {
          answer: "Unsupported Content-Type. Use JSON or multipart/form-data.",
          transcript: null,
          passages: [],
          cited_ids: [],
          refused: true,
          error: ErrorType.NO_QUERY,
          timings: { total: 0 },
        },
        { status: 415 },
      );
    }
  } catch {
    return NextResponse.json(
      {
        answer: "Failed to parse request payload.",
        transcript: null,
        passages: [],
        cited_ids: [],
        refused: true,
        error: ErrorType.NO_QUERY,
        timings: { total: 0 },
      },
      { status: 400 },
    );
  }

  const result = await runRAGPipeline({ audioFile, queryText, topK });
  return NextResponse.json(result.body, { status: result.status });
}

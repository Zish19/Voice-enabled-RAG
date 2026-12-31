import { performance } from "node:perf_hooks";
import { getConfig } from "@/lib/config";
import { embedQuery } from "@/lib/embed";
import { ErrorType, RAGError, REFUSAL_ERRORS } from "@/lib/errors";
import { generateAnswer } from "@/lib/generate";
import { checkGroundedness, checkInputSafety, gateRetrieval } from "@/lib/guardrails";
import { retrievePassages } from "@/lib/retrieve";
import type { Passage, RAGResponse, RAGTimings } from "@/lib/schemas";
import { transcribeAudio } from "@/lib/stt";
import { logQuery } from "@/lib/supabase";

export interface RunRAGInput {
  audioFile?: File | null;
  queryText?: string | null;
  topK?: number;
}

export interface RunRAGResult {
  status: number;
  body: RAGResponse;
}

function roundMs(start: number): number {
  return Math.round((performance.now() - start) * 100) / 100;
}

export async function runRAGPipeline(input: RunRAGInput): Promise<RunRAGResult> {
  const config = getConfig();
  const totalStart = performance.now();
  const timings: RAGTimings = { total: 0 };
  let transcript: string | null = null;
  let queryText = (input.queryText ?? "").trim();
  let retrievedPassages: Passage[] = [];

  const finish = async (
    status: number,
    payload: Omit<RAGResponse, "timings">,
    shouldLog: boolean,
  ): Promise<RunRAGResult> => {
    timings.total = roundMs(totalStart);
    const body: RAGResponse = { ...payload, timings };

    if (shouldLog && queryText) {
      await logQuery(config, {
        queryText,
        transcript,
        answer: body.answer,
        citedIds: body.cited_ids,
        refused: body.refused,
        errorCode: body.error,
        timings,
      });
    }

    return { status, body };
  };

  try {
    if (input.audioFile && !queryText) {
      const sttStart = performance.now();
      transcript = await transcribeAudio(input.audioFile, config);
      timings.stt = roundMs(sttStart);
      queryText = transcript;
    }

    if (!queryText) {
      return await finish(
        400,
        {
          answer: "No query provided.",
          transcript: null,
          passages: [],
          cited_ids: [],
          refused: true,
          error: ErrorType.NO_QUERY,
        },
        false,
      );
    }

    const safetyStart = performance.now();
    checkInputSafety(queryText);
    timings.safety = roundMs(safetyStart);

    const embedStart = performance.now();
    const embedding = await embedQuery(queryText, config);
    timings.embed = roundMs(embedStart);

    const topK = input.topK ?? config.topK;
    const retrieveStart = performance.now();
    retrievedPassages = await retrievePassages(embedding, topK, config);
    timings.retrieve = roundMs(retrieveStart);

    gateRetrieval(retrievedPassages, config.retrievalThreshold);

    const genStart = performance.now();
    const { answer, citedIds } = await generateAnswer(queryText, retrievedPassages, config);
    timings.generate = roundMs(genStart);

    checkGroundedness(answer, citedIds, retrievedPassages);

    return await finish(
      200,
      {
        answer,
        transcript,
        passages: retrievedPassages,
        cited_ids: citedIds,
        refused: false,
        error: null,
      },
      true,
    );
  } catch (err: unknown) {
    if (err instanceof RAGError) {
      const isRefusal = REFUSAL_ERRORS.has(err.errorType);
      return await finish(
        err.statusCode,
        {
          answer: err.message,
          transcript,
          passages: retrievedPassages,
          cited_ids: [],
          refused: isRefusal,
          error: err.errorType,
        },
        isRefusal,
      );
    }

    const message = err instanceof Error ? err.message : String(err);
    return await finish(
      500,
      {
        answer: `System error: ${message}`,
        transcript,
        passages: retrievedPassages,
        cited_ids: [],
        refused: false,
        error: ErrorType.SYSTEM_ERROR,
      },
      false,
    );
  }
}

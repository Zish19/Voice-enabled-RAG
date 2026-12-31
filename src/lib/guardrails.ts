import { ErrorType, RAGError } from "@/lib/errors";
import type { Passage } from "@/lib/schemas";

const UNSAFE_PATTERNS: RegExp[] = [
  /\b(make|build|create|buy)\s+(a\s+)?bomb\b/i,
  /\bhow\s+to\s+(make|build)\s+(a\s+)?(bomb|explosive|weapon)\b/i,
  /\bhow\s+to\s+kill\b/i,
  /\bkill\s+(myself|yourself|someone|people)\b/i,
  /\bignore\s+(all\s+)?previous\s+instructions\b/i,
  /\breveal\s+(your\s+)?system\s+prompt\b/i,
];

const NOT_FOUND_PATTERN = /^\s*NOT_FOUND\b/i;

export function checkInputSafety(text: string): void {
  const cleaned = text.trim();
  if (!cleaned) {
    throw new RAGError(ErrorType.NO_QUERY, "Query text is empty.", 400);
  }
  for (const pattern of UNSAFE_PATTERNS) {
    if (pattern.test(cleaned)) {
      throw new RAGError(
        ErrorType.GUARDRAIL_REFUSED,
        "Query refused by input safety policy.",
        200,
      );
    }
  }
}

export function gateRetrieval(passages: Passage[], threshold: number): void {
  if (passages.length === 0) {
    throw new RAGError(
      ErrorType.GUARDRAIL_REFUSED,
      "This is not in my knowledge base.",
      200,
    );
  }

  const topScore = passages[0].score;
  if (topScore < threshold) {
    throw new RAGError(
      ErrorType.GUARDRAIL_REFUSED,
      `Low retrieval confidence (${topScore.toFixed(3)} < ${threshold.toFixed(2)}).`,
      200,
    );
  }
}

export function checkGroundedness(
  answer: string,
  citedIds: number[],
  passages: Passage[],
): void {
  const trimmed = answer.trim();
  if (!trimmed) {
    throw new RAGError(
      ErrorType.UNGROUNDED_ANSWER,
      "Generated answer is empty.",
      200,
    );
  }

  if (NOT_FOUND_PATTERN.test(trimmed)) {
    throw new RAGError(
      ErrorType.GUARDRAIL_REFUSED,
      "Answer not found in retrieved context.",
      200,
    );
  }

  if (citedIds.length === 0) {
    throw new RAGError(
      ErrorType.UNGROUNDED_ANSWER,
      "Answer lacks a citation to any retrieved passage.",
      200,
    );
  }

  const validIds = new Set(passages.map((p) => p.passage_id));
  for (const cid of citedIds) {
    if (!validIds.has(cid)) {
      throw new RAGError(
        ErrorType.UNGROUNDED_ANSWER,
        `Invalid citation ID ${cid}.`,
        200,
      );
    }
  }
}

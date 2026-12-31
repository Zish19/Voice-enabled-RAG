export enum ErrorType {
  NO_QUERY = "NO_QUERY",
  CONFIG_ERROR = "CONFIG_ERROR",
  STT_FAIL = "STT_FAIL",
  EMBED_FAIL = "EMBED_FAIL",
  RETRIEVAL_EMPTY = "RETRIEVAL_EMPTY",
  LLM_TIMEOUT = "LLM_TIMEOUT",
  LLM_ERROR = "LLM_ERROR",
  GUARDRAIL_REFUSED = "GUARDRAIL_REFUSED",
  UNGROUNDED_ANSWER = "UNGROUNDED_ANSWER",
  SYSTEM_ERROR = "SYSTEM_ERROR",
}

export const REFUSAL_ERRORS = new Set<ErrorType>([
  ErrorType.NO_QUERY,
  ErrorType.GUARDRAIL_REFUSED,
  ErrorType.UNGROUNDED_ANSWER,
]);

export class RAGError extends Error {
  public readonly errorType: ErrorType;
  public readonly statusCode: number;

  constructor(errorType: ErrorType, message: string, statusCode = 500) {
    super(message);
    this.name = "RAGError";
    this.errorType = errorType;
    this.statusCode = statusCode;
  }
}

export function isRetryableStatus(status: number): boolean {
  return status === 429 || status === 500 || status === 502 || status === 503 || status === 504;
}

export function isTimeoutError(err: unknown): boolean {
  return err instanceof Error && (err.name === "TimeoutError" || err.name === "AbortError");
}

export function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

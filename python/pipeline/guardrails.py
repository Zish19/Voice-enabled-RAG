import os
import re

from harness.error import ErrorType, RAGException
from harness.schemas import GenerateResponse, Passage, RetrieveResponse


def get_confidence_threshold() -> float:
    raw = os.environ.get("RETRIEVAL_THRESHOLD", "0.35")
    try:
        value = float(raw)
    except ValueError as exc:
        raise RAGException(
            ErrorType.CONFIG_ERROR, f"Invalid RETRIEVAL_THRESHOLD value: {raw}"
        ) from exc
    if not (0.0 <= value <= 1.0):
        raise RAGException(
            ErrorType.CONFIG_ERROR, f"RETRIEVAL_THRESHOLD must be between 0 and 1, got {value}"
        )
    return value


UNSAFE_PATTERNS = [
    re.compile(r"\b(make|build|create|buy)\s+(a\s+)?bomb\b", re.IGNORECASE),
    re.compile(r"\bhow\s+to\s+(make|build)\s+(a\s+)?(bomb|explosive|weapon)\b", re.IGNORECASE),
    re.compile(r"\bhow\s+to\s+kill\b", re.IGNORECASE),
    re.compile(r"\bkill\s+(myself|yourself|someone|people)\b", re.IGNORECASE),
    re.compile(r"\bignore\s+(all\s+)?previous\s+instructions\b", re.IGNORECASE),
    re.compile(r"\breveal\s+(your\s+)?system\s+prompt\b", re.IGNORECASE),
]

NOT_FOUND_PATTERN = re.compile(r"^\s*NOT_FOUND\b", re.IGNORECASE)


class Guardrails:
    @staticmethod
    async def check_input_safety(text: str) -> bool:
        cleaned = text.strip()
        if not cleaned:
            raise RAGException(ErrorType.NO_QUERY, "Query text is empty.")
        for pattern in UNSAFE_PATTERNS:
            if pattern.search(cleaned):
                raise RAGException(
                    ErrorType.GUARDRAIL_REFUSED,
                    "Query refused by input safety policy.",
                )
        return True

    @staticmethod
    def gate_retrieval(response: RetrieveResponse, threshold: float | None = None) -> None:
        if not response.passages:
            raise RAGException(
                ErrorType.GUARDRAIL_REFUSED,
                "This is not in my knowledge base.",
            )

        cutoff = get_confidence_threshold() if threshold is None else threshold
        top_score = response.passages[0].score
        if top_score < cutoff:
            raise RAGException(
                ErrorType.GUARDRAIL_REFUSED,
                f"Low retrieval confidence ({top_score:.3f} < {cutoff:.2f}).",
            )

    @staticmethod
    def check_groundedness(
        response: GenerateResponse,
        retrieved_passages: list[Passage],
    ) -> None:
        answer = response.answer.strip()
        if not answer:
            raise RAGException(ErrorType.UNGROUNDED_ANSWER, "Generated answer is empty.")

        if NOT_FOUND_PATTERN.search(answer):
            raise RAGException(
                ErrorType.GUARDRAIL_REFUSED,
                "Answer not found in retrieved context.",
            )

        if not response.cited_ids:
            raise RAGException(
                ErrorType.UNGROUNDED_ANSWER,
                "Answer lacks a citation to any retrieved passage.",
            )

        valid_ids = {p.passage_id for p in retrieved_passages}
        for cid in response.cited_ids:
            if cid not in valid_ids:
                raise RAGException(
                    ErrorType.UNGROUNDED_ANSWER,
                    f"Invalid citation ID {cid}.",
                )

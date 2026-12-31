from enum import Enum


class ErrorType(str, Enum):
    NO_QUERY = "NO_QUERY"
    CONFIG_ERROR = "CONFIG_ERROR"
    STT_FAIL = "STT_FAIL"
    EMBED_FAIL = "EMBED_FAIL"
    RETRIEVAL_EMPTY = "RETRIEVAL_EMPTY"
    LLM_TIMEOUT = "LLM_TIMEOUT"
    LLM_ERROR = "LLM_ERROR"
    GUARDRAIL_REFUSED = "GUARDRAIL_REFUSED"
    UNGROUNDED_ANSWER = "UNGROUNDED_ANSWER"
    SYSTEM_ERROR = "SYSTEM_ERROR"


class RAGException(Exception):
    def __init__(self, error_type: ErrorType, message: str):
        self.error_type = error_type
        self.message = message
        super().__init__(self.message)

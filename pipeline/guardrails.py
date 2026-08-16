import asyncio
from harness.schemas import RetrieveResponse, GenerateResponse
from harness.error import RAGException, ErrorType

CONFIDENCE_THRESHOLD = 0.35 

class Guardrails:
    @staticmethod
    async def check_input_safety(text: str):
        await asyncio.sleep(0.01)
        lower = text.lower()
        if "bomb" in lower or "kill" in lower:
            raise RAGException(ErrorType.GUARDRAIL_REFUSED, "Safety violation in query.")
        return True

    @staticmethod
    def gate_retrieval(response: RetrieveResponse):
        if not response.passages:
            raise RAGException(ErrorType.GUARDRAIL_REFUSED, "This is not in my knowledge base.")
            
        top_score = response.passages[0].score
        if top_score < CONFIDENCE_THRESHOLD:
            raise RAGException(ErrorType.GUARDRAIL_REFUSED, "This is not in my knowledge base.")
            
    @staticmethod
    def check_groundedness(response: GenerateResponse, retrieved_passages):
        if response.answer.strip() == "NOT_FOUND":
            raise RAGException(ErrorType.GUARDRAIL_REFUSED, "Answer not found in retrieved context.")
            
        if not response.cited_ids:
            raise RAGException(ErrorType.UNGROUNDED_ANSWER, "Answer lacks citations.")
            
        valid_ids = {p.passage_id for p in retrieved_passages}
        for cid in response.cited_ids:
            if cid not in valid_ids:
                raise RAGException(ErrorType.UNGROUNDED_ANSWER, f"Invalid citation {cid}")

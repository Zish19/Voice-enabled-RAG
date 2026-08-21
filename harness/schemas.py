from pydantic import BaseModel, Field
from typing import List, Optional
from .error import ErrorType

class STTRequest(BaseModel):
    audio_path: str

class STTResponse(BaseModel):
    transcript: str

class EmbedRequest(BaseModel):
    text: str

class EmbedResponse(BaseModel):
    embedding: List[float]

class RetrieveRequest(BaseModel):
    query_embedding: List[float]
    top_k: int = 10

class Passage(BaseModel):
    passage_id: int
    content: str
    score: float

class RetrieveResponse(BaseModel):
    passages: List[Passage]

class GenerateRequest(BaseModel):
    query: str
    passages: List[Passage]

class GenerateResponse(BaseModel):
    answer: str
    cited_ids: List[int]

class FinalResponse(BaseModel):
    answer: str
    error: Optional[str] = None
    timings: dict = Field(default_factory=dict)

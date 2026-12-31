from typing import List, Optional
from pydantic import BaseModel, Field


class STTRequest(BaseModel):
    audio_path: str = Field(min_length=1)


class STTResponse(BaseModel):
    transcript: str


class EmbedRequest(BaseModel):
    text: str = Field(min_length=1)


class EmbedResponse(BaseModel):
    embedding: List[float]


class RetrieveRequest(BaseModel):
    query_embedding: List[float] = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)


class Passage(BaseModel):
    passage_id: int
    content: str
    score: float


class RetrieveResponse(BaseModel):
    passages: List[Passage]


class GenerateRequest(BaseModel):
    query: str = Field(min_length=1)
    passages: List[Passage] = Field(min_length=1)


class GenerateResponse(BaseModel):
    answer: str
    cited_ids: List[int]


class FinalResponse(BaseModel):
    answer: str
    transcript: Optional[str] = None
    passages: List[Passage] = Field(default_factory=list)
    cited_ids: List[int] = Field(default_factory=list)
    refused: bool = False
    error: Optional[str] = None
    timings: dict[str, float] = Field(default_factory=dict)

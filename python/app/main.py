import asyncio
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from harness.error import ErrorType, RAGException
from harness.schemas import (
    EmbedRequest,
    FinalResponse,
    GenerateRequest,
    RetrieveRequest,
    STTRequest,
)
from pipeline.embed import EmbedderComponent
from pipeline.generate import GeneratorComponent
from pipeline.guardrails import Guardrails
from pipeline.retrieve import RetrieverComponent
from pipeline.stt import STTComponent

MAX_AUDIO_BYTES = 25 * 1024 * 1024  # Groq Whisper limit
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac", ".mp4", ".mpeg", ".mpga"}

_components: dict[str, object] = {}


def _get_stt() -> STTComponent:
    if "stt" not in _components:
        _components["stt"] = STTComponent()
    return _components["stt"]  # type: ignore[return-value]


def _get_embedder() -> EmbedderComponent:
    if "embedder" not in _components:
        _components["embedder"] = EmbedderComponent()
    return _components["embedder"]  # type: ignore[return-value]


def _get_retriever() -> RetrieverComponent:
    if "retriever" not in _components:
        _components["retriever"] = RetrieverComponent()
    return _components["retriever"]  # type: ignore[return-value]


def _get_generator() -> GeneratorComponent:
    if "generator" not in _components:
        _components["generator"] = GeneratorComponent()
    return _components["generator"]  # type: ignore[return-value]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    for key in ("stt", "generator"):
        comp = _components.pop(key, None)
        if comp is not None and hasattr(comp, "close"):
            await comp.close()  # type: ignore[attr-defined]


app = FastAPI(title="Voice RAG API", version="2.0.0", lifespan=lifespan)

raw_origins = os.environ.get("CORS_ORIGINS", "http://localhost:3000")
cors_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "groq_configured": bool(os.environ.get("GROQ_API_KEY")),
        "model": os.environ.get("GROQ_MODEL") or os.environ.get("LLM_MODEL") or "openai/gpt-oss-20b",
    }


@app.post("/rag", response_model=FinalResponse)
async def voice_rag(
    audio: UploadFile | None = File(default=None),
    query_text: str | None = Form(default=None),
):
    total_start = time.perf_counter()
    timings: dict[str, float] = {}
    temp_audio_path: str | None = None
    transcript: str | None = None
    cleaned_query = (query_text or "").strip()

    try:
        if audio is not None and not cleaned_query:
            audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
            if len(audio_bytes) > MAX_AUDIO_BYTES:
                raise RAGException(ErrorType.STT_FAIL, "Audio file exceeds 25 MB limit.")
            if not audio_bytes:
                raise RAGException(ErrorType.STT_FAIL, "Uploaded audio file is empty.")

            ext = Path(audio.filename or "audio.wav").suffix.lower()
            if ext not in ALLOWED_AUDIO_EXTENSIONS:
                ext = ".wav"

            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(audio_bytes)
                temp_audio_path = tmp.name

            t0 = time.perf_counter()
            stt_resp = await _get_stt()(STTRequest(audio_path=temp_audio_path))
            timings["stt"] = round((time.perf_counter() - t0) * 1000, 2)
            transcript = stt_resp.transcript
            cleaned_query = transcript

        if not cleaned_query:
            return FinalResponse(
                answer="No query provided.",
                error=ErrorType.NO_QUERY.value,
                refused=True,
                timings=timings,
            )

        t_embed = time.perf_counter()
        embed_task = asyncio.create_task(_get_embedder()(EmbedRequest(text=cleaned_query)))
        t_safety = time.perf_counter()
        safety_task = asyncio.create_task(Guardrails.check_input_safety(cleaned_query))

        # Run safety and embedding concurrently while ensuring both complete cleanly.
        results = await asyncio.gather(embed_task, safety_task, return_exceptions=True)
        embed_result, safety_result = results
        timings["embed"] = round((time.perf_counter() - t_embed) * 1000, 2)
        timings["safety"] = round((time.perf_counter() - t_safety) * 1000, 2)

        if isinstance(safety_result, BaseException):
            raise safety_result
        if isinstance(embed_result, BaseException):
            raise embed_result

        t0 = time.perf_counter()
        top_k = int(os.environ.get("TOP_K", "5"))
        retrieve_resp = await _get_retriever()(
            RetrieveRequest(query_embedding=embed_result.embedding, top_k=top_k)
        )
        timings["retrieve"] = round((time.perf_counter() - t0) * 1000, 2)

        try:
            Guardrails.gate_retrieval(retrieve_resp)
        except RAGException as exc:
            timings["total"] = round((time.perf_counter() - total_start) * 1000, 2)
            return FinalResponse(
                answer=exc.message,
                transcript=transcript,
                passages=retrieve_resp.passages,
                refused=True,
                error=exc.error_type.value,
                timings=timings,
            )

        t0 = time.perf_counter()
        gen_resp = await _get_generator()(
            GenerateRequest(query=cleaned_query, passages=retrieve_resp.passages)
        )
        timings["generate"] = round((time.perf_counter() - t0) * 1000, 2)

        try:
            Guardrails.check_groundedness(gen_resp, retrieve_resp.passages)
        except RAGException as exc:
            timings["total"] = round((time.perf_counter() - total_start) * 1000, 2)
            return FinalResponse(
                answer=exc.message,
                transcript=transcript,
                passages=retrieve_resp.passages,
                cited_ids=gen_resp.cited_ids,
                refused=True,
                error=exc.error_type.value,
                timings=timings,
            )

        timings["total"] = round((time.perf_counter() - total_start) * 1000, 2)
        return FinalResponse(
            answer=gen_resp.answer,
            transcript=transcript,
            passages=retrieve_resp.passages,
            cited_ids=gen_resp.cited_ids,
            refused=False,
            timings=timings,
        )
    except RAGException as exc:
        timings["total"] = round((time.perf_counter() - total_start) * 1000, 2)
        is_refusal = exc.error_type in {
            ErrorType.GUARDRAIL_REFUSED,
            ErrorType.UNGROUNDED_ANSWER,
            ErrorType.NO_QUERY,
        }
        return FinalResponse(
            answer=exc.message,
            transcript=transcript,
            refused=is_refusal,
            error=exc.error_type.value,
            timings=timings,
        )
    except Exception as exc:
        timings["total"] = round((time.perf_counter() - total_start) * 1000, 2)
        return FinalResponse(
            answer=f"System error: {exc}",
            transcript=transcript,
            refused=False,
            error=ErrorType.SYSTEM_ERROR.value,
            timings=timings,
        )
    finally:
        if temp_audio_path and os.path.exists(temp_audio_path):
            try:
                os.remove(temp_audio_path)
            except OSError:
                pass


if os.environ.get("ENABLE_GRADIO") == "1":
    import gradio as gr
    from app.ui import demo

    app = gr.mount_gradio_app(app, demo, path="/ui")

import asyncio
import mimetypes
import os
from pathlib import Path

import httpx

from harness.error import ErrorType, RAGException
from harness.schemas import STTRequest, STTResponse

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class STTComponent:
    def __init__(self):
        self.api_key = os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise RAGException(ErrorType.CONFIG_ERROR, "GROQ_API_KEY environment variable is not set.")

        self.url = os.environ.get(
            "GROQ_STT_URL", "https://api.groq.com/openai/v1/audio/transcriptions"
        )
        self.model_name = os.environ.get("GROQ_STT_MODEL", "whisper-large-v3-turbo")
        timeout_seconds = float(os.environ.get("STT_TIMEOUT_SECONDS", "20.0"))
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=httpx.Timeout(timeout_seconds, connect=5.0),
        )

    async def close(self) -> None:
        await self.client.aclose()

    async def __call__(self, request: STTRequest) -> STTResponse:
        audio_path = Path(request.audio_path)
        if not audio_path.exists():
            raise RAGException(ErrorType.STT_FAIL, "Audio file not found.")

        audio_bytes = await asyncio.to_thread(audio_path.read_bytes)
        if not audio_bytes:
            raise RAGException(ErrorType.STT_FAIL, "Audio file is empty.")

        mime_type, _ = mimetypes.guess_type(audio_path.name)
        if not mime_type:
            mime_type = "audio/wav"

        last_error: Exception | None = None
        for attempt in range(2):
            try:
                files = {"file": (audio_path.name, audio_bytes, mime_type)}
                data = {"model": self.model_name}
                response = await self.client.post(self.url, files=files, data=data)

                if response.status_code in RETRYABLE_STATUS_CODES and attempt == 0:
                    await asyncio.sleep(0.2)
                    continue

                response.raise_for_status()
                result = response.json()
                transcript = (result.get("text") or "").strip()
                if not transcript:
                    raise RAGException(ErrorType.STT_FAIL, "Whisper returned an empty transcript.")
                return STTResponse(transcript=transcript)
            except RAGException:
                raise
            except httpx.TimeoutException as exc:
                last_error = exc
                if attempt == 0:
                    await asyncio.sleep(0.2)
                    continue
                raise RAGException(ErrorType.STT_FAIL, "STT request timed out.") from exc
            except httpx.HTTPStatusError as exc:
                raise RAGException(
                    ErrorType.STT_FAIL,
                    f"STT HTTP {exc.response.status_code}: {exc.response.text[:240]}",
                ) from exc
            except Exception as exc:
                raise RAGException(ErrorType.STT_FAIL, f"STT failed: {exc}") from exc

        raise RAGException(ErrorType.STT_FAIL, f"STT failed after retry: {last_error}")

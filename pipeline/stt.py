import os
import httpx
from tenacity import retry, stop_after_attempt, wait_fixed
from harness.schemas import STTRequest, STTResponse
from harness.error import RAGException, ErrorType

class STTComponent:
    def __init__(self):
        self.api_key = os.environ.get("GROQ_API_KEY") or os.environ.get("SARVAM_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY environment variable not set")
        self.url = "https://api.groq.com/openai/v1/audio/transcriptions"
        self.model_name = "whisper-large-v3-turbo"
        
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=10.0
        )

    @retry(stop=stop_after_attempt(2), wait=wait_fixed(0.1))
    async def __call__(self, request: STTRequest) -> STTResponse:
        try:
            with open(request.audio_path, "rb") as f:
                files = {"file": (os.path.basename(request.audio_path), f.read(), "audio/wav")}
                data = {"model": self.model_name}
                response = await self.client.post(self.url, files=files, data=data)
            
            response.raise_for_status()
            result = response.json()
            transcript = result.get("text", "")
            return STTResponse(transcript=transcript)
        except httpx.TimeoutException:
            raise RAGException(ErrorType.STT_FAIL, "STT timeout")
        except Exception as e:
            raise RAGException(ErrorType.STT_FAIL, f"STT failed: {str(e)}")

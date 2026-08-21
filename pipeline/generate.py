import os
import httpx
from tenacity import retry, stop_after_attempt, wait_fixed
from harness.schemas import GenerateRequest, GenerateResponse, Passage
from harness.error import RAGException, ErrorType

class GeneratorComponent:
    def __init__(self):
        self.api_key = os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY environment variable not set")
        
        self.url = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1/chat/completions")
        self.model_name = os.environ.get("GROQ_MODEL") or os.environ.get("LLM_MODEL") or "openai/gpt-oss-20b"
        
        self.client = httpx.AsyncClient(
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            },
            timeout=httpx.Timeout(5.0, connect=2.0)
        )
        
    @retry(stop=stop_after_attempt(2), wait=wait_fixed(0.1))
    async def __call__(self, request: GenerateRequest) -> GenerateResponse:
        try:
            system_prompt = (
                "You are an assistant. Answer the user query using strictly the provided passages. "
                "Respond strictly in Hindi (using Devanagari script) or English based on the query language. Never use Urdu or Perso-Arabic characters. "
                "Always start your response with the cited passage ID, e.g., '[Passage ID <id>] <answer>'. "
                "If the answer is not in the passages, reply strictly 'NOT_FOUND'. "
                "Keep the answer very brief."
            )
            
            passages_text = "\n".join([
                f"Passage ID {p.passage_id}: {p.content}" for p in request.passages
            ])
            
            user_prompt = f"Query: {request.query}\n\nPassages:\n{passages_text}"
            
            payload = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "reasoning_effort": "low",
                "max_completion_tokens": 1024,
                "temperature": 0.1
            }
            
            response = await self.client.post(self.url, json=payload)
            response.raise_for_status()
            
            data = response.json()
            message_obj = data["choices"][0]["message"]
            answer = (message_obj.get("content") or "").strip()
            
            if not answer and message_obj.get("reasoning"):
                # Fallback if content is unexpectedly empty but reasoning exists
                answer = message_obj["reasoning"].strip()
            
            cited_ids = []
            for p in request.passages:
                if str(p.passage_id) in answer:
                    cited_ids.append(p.passage_id)
                    
            if not cited_ids and request.passages and "NOT_FOUND" not in answer:
                top_p = request.passages[0]
                cited_ids.append(top_p.passage_id)
                answer = f"[Passage ID {top_p.passage_id}] {answer}"
                    
            return GenerateResponse(answer=answer, cited_ids=cited_ids)
        except httpx.HTTPStatusError as e:
            error_msg = f"HTTP {e.response.status_code}: {e.response.text}"
            raise RAGException(ErrorType.LLM_ERROR, f"LLM error - {error_msg}")
        except httpx.TimeoutException:
            raise RAGException(ErrorType.LLM_TIMEOUT, "LLM timeout")
        except Exception as e:
            raise RAGException(ErrorType.LLM_ERROR, f"LLM failed: {str(e)}")

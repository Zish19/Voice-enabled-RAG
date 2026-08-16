import time
import asyncio
from dotenv import load_dotenv
load_dotenv()
import os
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from harness.schemas import STTRequest, EmbedRequest, RetrieveRequest, GenerateRequest, FinalResponse
from harness.error import RAGException, ErrorType
from pipeline.stt import STTComponent
from pipeline.embed import EmbedderComponent
from pipeline.retrieve import RetrieverComponent
from pipeline.generate import GeneratorComponent
from pipeline.guardrails import Guardrails
import uvicorn

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"])

stt = STTComponent()
embedder = EmbedderComponent()
retriever = RetrieverComponent()
generator = GeneratorComponent()

@app.post("/rag", response_model=FinalResponse)
async def voice_rag(audio: UploadFile = File(None), query_text: str = Form(None)):
    timings = {}
    temp_audio_path = None
    
    if audio:
        temp_audio_path = f"temp_{time.time()}.wav"
        with open(temp_audio_path, "wb") as f:
            f.write(await audio.read())
            
        try:
            t0 = time.time()
            stt_resp = await stt(STTRequest(audio_path=temp_audio_path))
            timings["stt"] = (time.time() - t0) * 1000
            if not query_text:
                query_text = stt_resp.transcript
        except Exception as e:
            if os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)
            return FinalResponse(answer=f"STT Error: {str(e)}", error="STT_FAIL", timings=timings)
        finally:
            if os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)
    
    if not query_text:
        return FinalResponse(answer="No query provided", error="NO_QUERY", timings=timings)
        
    try:
        t0 = time.time()
        embed_task = asyncio.create_task(embedder(EmbedRequest(text=query_text)))
        safety_task = asyncio.create_task(Guardrails.check_input_safety(query_text))
        
        embed_resp, _ = await asyncio.gather(embed_task, safety_task)
        timings["embed"] = (time.time() - t0) * 1000
        
        t0 = time.time()
        retrieve_resp = await retriever(RetrieveRequest(query_embedding=embed_resp.embedding))
        timings["retrieve"] = (time.time() - t0) * 1000
        
        Guardrails.gate_retrieval(retrieve_resp)
        
        t0 = time.time()
        gen_resp = await generator(GenerateRequest(query=query_text, passages=retrieve_resp.passages))
        timings["generate"] = (time.time() - t0) * 1000
        
        Guardrails.check_groundedness(gen_resp, retrieve_resp.passages)
        
        return FinalResponse(answer=gen_resp.answer, timings=timings)
        
    except RAGException as e:
        return FinalResponse(answer=f"Error: {e.message}", error=e.error_type.value, timings=timings)
    except Exception as e:
        import tenacity
        if isinstance(e, tenacity.RetryError):
            try:
                e.reraise()
            except RAGException as inner:
                return FinalResponse(answer=f"Error: {inner.message}", error=inner.error_type.value, timings=timings)
            except Exception as inner:
                return FinalResponse(answer=f"System Error: {str(inner)}", error="SYSTEM_ERROR", timings=timings)
        return FinalResponse(answer=f"System Error: {str(e)}", error="SYSTEM_ERROR", timings=timings)
    finally:
        if temp_audio_path and os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)

from app.ui import demo
import gradio as gr
app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

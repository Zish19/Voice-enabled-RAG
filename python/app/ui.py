import html
import json
import os
from pathlib import Path

import gradio as gr
import httpx

CSS = """
:root {
    --primary-color: #111111;
    --bg-color: #fafafa;
    --text-color: #111111;
    --error-color: #dc2626;
    font-family: system-ui, -apple-system, sans-serif;
}
body {
    background-color: var(--bg-color);
    color: var(--text-color);
}
.error-banner {
    background-color: #fee2e2;
    color: var(--error-color);
    padding: 12px 16px;
    border-left: 3px solid var(--error-color);
    margin-bottom: 12px;
}
.ok-banner {
    padding: 8px 0;
    color: #15803d;
    font-weight: 500;
}
"""


def _api_url() -> str:
    explicit = os.environ.get("API_BASE_URL")
    if explicit:
        return f"{explicit.rstrip('/')}/rag"
    port = os.environ.get("PORT", "7860")
    return f"http://127.0.0.1:{port}/rag"


def process_query(audio_filepath: str | None, query_text: str | None):
    text = (query_text or "").strip()
    if not audio_filepath and not text:
        return "Provide a question or audio recording.", "", ""

    try:
        data_form = {"query_text": text} if text else {}
        with httpx.Client(timeout=30.0) as client:
            if audio_filepath and not text:
                audio_path = Path(audio_filepath)
                with audio_path.open("rb") as f:
                    response = client.post(
                        _api_url(),
                        files={"audio": (audio_path.name, f.read())},
                        data=data_form,
                    )
            else:
                response = client.post(_api_url(), data=data_form)

        if response.status_code != 200:
            return f"HTTP Error {response.status_code}", "Request failed.", ""

        payload = response.json()
        timings = json.dumps(payload.get("timings", {}), indent=2)
        if payload.get("error"):
            safe_error = html.escape(str(payload["error"]))
            safe_answer = html.escape(str(payload.get("answer", "Refused")))
            banner = f"<div class='error-banner'>{safe_error}: {safe_answer}</div>"
            return banner, payload.get("answer", ""), timings

        answer = payload.get("answer", "")
        transcript = payload.get("transcript")
        if transcript:
            answer = f"Transcript: {transcript}\n\n{answer}"
        return "<div class='ok-banner'>Answered</div>", answer, timings
    except Exception as exc:
        safe_exc = html.escape(str(exc))
        return f"<div class='error-banner'>Request failed: {safe_exc}</div>", "Failed", ""


with gr.Blocks(title="Voice RAG (Legacy Gradio UI)") as demo:
    gr.Markdown("# Voice RAG")
    gr.Markdown("Ask a question by voice or text against the MSMARCO-XI dataset.")

    with gr.Row():
        with gr.Column(scale=1):
            text_input = gr.Textbox(label="Text query", placeholder="Ask in Hindi or English...")
            audio_input = gr.Audio(sources=["microphone"], type="filepath", label="Voice input")
            submit_btn = gr.Button("Ask", variant="primary")

        with gr.Column(scale=2):
            status_html = gr.HTML("Ready")
            answer_box = gr.Textbox(label="Answer", lines=6)
            timing_box = gr.Textbox(label="Latency (ms)", lines=6)

    submit_btn.click(
        fn=process_query,
        inputs=[audio_input, text_input],
        outputs=[status_html, answer_box, timing_box],
    )


if __name__ == "__main__":
    demo.launch(css=CSS)

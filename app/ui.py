import gradio as gr
import requests
import json

CSS = """
:root {
    --primary-color: #2563eb;
    --bg-color: #f8fafc;
    --text-color: #0f172a;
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
    padding: 16px;
    border-left: 4px solid var(--error-color);
    margin-bottom: 16px;
}
"""

def process_audio(audio_filepath):
    if not audio_filepath:
        return "Empty Input", "No audio provided", ""
        
    try:
        with open(audio_filepath, "rb") as f:
            files = {"audio": f}
            response = requests.post("http://localhost:7860/rag", files=files)
            
        if response.status_code != 200:
            return f"HTTP Error {response.status_code}", "Request failed", ""
            
        data = response.json()
        if data.get("error"):
            banner = f"<div class='error-banner'>Refusal: {data['error']} - {data['answer']}</div>"
            return banner, data.get("answer", "Refused"), json.dumps(data.get("timings", {}), indent=2)
            
        return "Success", data.get("answer", ""), json.dumps(data.get("timings", {}), indent=2)
    except Exception as e:
        return f"System Error: {str(e)}", "Failed", ""

with gr.Blocks(css=CSS) as demo:
    gr.Markdown("# Voice RAG System")
    gr.Markdown("Speak a question to query the MS MARCO dataset.")
    
    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(sources=["microphone"], type="filepath", label="Voice Input")
            submit_btn = gr.Button("Submit", variant="primary")
            
        with gr.Column(scale=2):
            status_html = gr.HTML("Ready")
            answer_box = gr.Textbox(label="Answer")
            timing_box = gr.Textbox(label="Latency (ms)")

    submit_btn.click(
        fn=process_audio,
        inputs=[audio_input],
        outputs=[status_html, answer_box, timing_box]
    )

if __name__ == "__main__":
    demo.launch()

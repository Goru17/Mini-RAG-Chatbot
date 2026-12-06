import os
import gradio as gr
import numpy as np
import faiss
from pypdf import PdfReader
from google import genai
from google.genai import types

# Set GEMINI_API_KEY as an environment variable before running.
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Set it as an environment variable "
        "before starting the app. Never commit your API key to GitHub."
    )

client = genai.Client(api_key=api_key)
chunks = []
index = None


def split_text(text, size=800):
    return [
        text[i:i + size]
        for i in range(0, len(text), size)
        if text[i:i + size].strip()
    ]


def get_embeddings(text_list, task):
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text_list,
        config=types.EmbedContentConfig(task_type=task)
    )
    return np.array(
        [item.values for item in result.embeddings],
        dtype="float32"
    )


def process_pdf(file_path):
    global chunks, index

    if not file_path:
        return "Please upload a PDF first."

    try:
        reader = PdfReader(file_path)
        extracted_text = "\n".join(
            page.extract_text() or "" for page in reader.pages
        )
        chunks = split_text(extracted_text)

        if not chunks:
            return "No readable text found. Try a text-based PDF."

        embeddings = get_embeddings(chunks, "RETRIEVAL_DOCUMENT")
        faiss.normalize_L2(embeddings)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        return f"PDF processed successfully! Total chunks: {len(chunks)}"
    except Exception as exc:
        return f"Could not process PDF: {exc}"


def ask_question(question):
    if index is None:
        return "Please upload and process a PDF first."
    if not question or not question.strip():
        return "Please enter a question."

    try:
        query_vector = get_embeddings([question], "RETRIEVAL_QUERY")
        faiss.normalize_L2(query_vector)
        scores, ids = index.search(query_vector, 3)

        retrieved = [chunks[i] for i in ids[0] if i >= 0]
        context = "\n\n".join(retrieved)

        prompt = f"""
Answer the question using ONLY the provided context.
If the answer is not present, say:
"The answer is not available in the uploaded document."

Context:
{context}

Question: {question}
"""
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text or "The model returned an empty response."
    except Exception as exc:
        return f"Could not generate an answer: {exc}"


def respond(message, history):
    if not message or not message.strip():
        return history or [], ""

    answer = ask_question(message)
    updated_history = list(history or [])
    updated_history.append({"role": "user", "content": message})
    updated_history.append({"role": "assistant", "content": answer})
    return updated_history, ""


custom_css = """
.gradio-container {
    background: #f4f7fc !important;
    color: #24324b !important;
}
#main-title {
    text-align: center;
    padding: 22px;
    background: linear-gradient(135deg, #e0ecff, #eee7ff);
    border-radius: 18px;
}
#main-title h1, #main-title h3, #main-title p {
    color: #3156a3 !important;
}
#sidebar, #chat-area {
    background: white !important;
    border: 1px solid #dce5f2;
    border-radius: 16px;
    padding: 16px;
}
.gradio-container label, .gradio-container p,
.gradio-container h2, .gradio-container h3,
.gradio-container span {
    color: #24324b !important;
}
.gradio-container input, .gradio-container textarea {
    background: white !important;
    color: #24324b !important;
}
button.primary {
    background: #789cf5 !important;
    color: white !important;
}
"""

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="purple",
        neutral_hue="slate"
    ),
    css=custom_css,
    title="NEXUS AI - RAG Chatbot"
) as demo:
    gr.HTML("""
    <div id="main-title">
        <h1>✨ NEXUS AI</h1>
        <h3>Intelligent Document Assistant</h3>
        <p>Upload your documents. Ask questions. Get context-based answers.</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1, elem_id="sidebar"):
            gr.Markdown("## 📁 Knowledge Base")
            pdf = gr.File(
                label="Upload PDF",
                file_types=[".pdf"],
                type="filepath"
            )
            process_btn = gr.Button("⚡ Process Document", variant="primary")
            status = gr.Textbox(label="Document Status", interactive=False)
            process_btn.click(process_pdf, inputs=pdf, outputs=status)

        with gr.Column(scale=3, elem_id="chat-area"):
            gr.Markdown("## 💬 Chat with your Document")
            chatbot = gr.Chatbot(
                height=430,
                type="messages",
                label="NEXUS AI Assistant"
            )
            msg = gr.Textbox(
                placeholder="Ask something about your PDF...",
                label="Your Question"
            )
            with gr.Row():
                send = gr.Button("➤ Send", variant="primary")
                clear = gr.Button("Clear Chat")

            send.click(respond, inputs=[msg, chatbot], outputs=[chatbot, msg])
            msg.submit(respond, inputs=[msg, chatbot], outputs=[chatbot, msg])
            clear.click(lambda: ([], ""), outputs=[chatbot, msg])

if __name__ == "__main__":
    demo.launch()

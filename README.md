# NEXUS AI — Mini RAG Chatbot

An AI-powered document question-answering application. Upload a text-based PDF, process it, and ask questions about its contents.

## Features
- PDF upload and text extraction
- Text chunking for manageable document sections
- Gemini embeddings for semantic representation
- FAISS similarity search to retrieve relevant chunks
- Gemini generation for context-grounded answers
- Gradio web interface

## Technology Stack
- Python
- Gradio
- PyPDF
- Google Gemini API (`google-genai`)
- FAISS
- NumPy

## How it works
1. Upload a PDF.
2. PyPDF extracts its text.
3. The text is split into chunks.
4. Gemini creates embeddings for the chunks.
5. FAISS indexes the embeddings and retrieves relevant chunks for a question.
6. Gemini generates an answer using the retrieved context.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set your Gemini API key as an environment variable (do not paste it into this repository):

```bash
export GEMINI_API_KEY="YOUR_API_KEY"
python app.py
```

On Windows PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
python app.py
```

The app opens locally in your browser. Keep the API key private and never commit it to GitHub.

## Notes
- Use a text-based PDF. Scanned/image-only PDFs may not contain extractable text.
- Gemini API access, model availability, and quotas depend on your Google AI Studio account.
- The current prototype processes one PDF at a time.
- This project does not include audio functionality.

## Screenshots
Add genuine screenshots of your running application to `RAG_Screenshots/`:
- `home.png` — application home screen
- `upload_processed.png` — PDF processed successfully
- `question_answer.png` — a question and its answer

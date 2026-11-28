# PDF Q&A Chatbot using RAG + Groq

**Live demo:** https://pdf-app-chatbot-khjkh5fq7h9m5pjrcgqtuz.streamlit.app

_(Free tier: the app may sleep when idle. Click "Wake up" and wait a few seconds.)_

## Overview
A Streamlit application that answers questions from an uploaded PDF.
It retrieves relevant text using local embeddings and FAISS, then
generates evidence-based answers with Groq. Every answer comes with a
supporting quote and a PDF page number, and the bot refuses when the
PDF does not contain the answer.

## Features
- PDF upload and text extraction (10 MB / 100 pages limit)
- One-time document processing per session
- Local embeddings (no embedding API needed)
- FAISS similarity search
- Groq streaming answers
- Supporting quotes and PDF page references
- Retrieved-context viewer
- Chat history
- Retrieval and generation timing
- Refusal when evidence is unavailable
- Clear error messages (missing key, scanned PDF, rate limit, timeout)

## Tech Stack
- Python, Streamlit
- LangChain (community, text-splitters, huggingface)
- Sentence Transformers: all-MiniLM-L6-v2
- FAISS (CPU)
- Groq: openai/gpt-oss-120b
- PyPDF
- Streamlit Community Cloud (deployment), Docker (optional)

## RAG Flow
PDF -> text extraction -> chunks (800 chars, 100 overlap) -> local embeddings -> FAISS
Question -> top-5 relevant chunks -> Groq -> answer + evidence quote + page number

## Run locally
1. Create a virtual environment and activate it.
2. Install dependencies:
   `python -m pip install -r requirements.txt`
3. Create a `.env` file:
   `GROQ_API_KEY=your_actual_key`
4. Start the app:
   `python -m streamlit run app.py`

## Run with Docker
```
docker build -t pdf-qa-chatbot .
docker run -p 8501:8501 -e GROQ_API_KEY=your_actual_key pdf-qa-chatbot
```
Then open http://localhost:8501

## Deployment
Deployed on Streamlit Community Cloud directly from this GitHub repository.
The Groq API key is stored in the app's Secrets settings
(`GROQ_API_KEY`), never in the code or the repository.

## Privacy
- The uploaded PDF is written to a temporary file only while it is being
  processed, and that file is deleted right after.
- Nothing is stored permanently; data lives in the user session only.
- The retrieved text passages and the question are sent to the Groq API
  to generate the answer. Do not upload confidential documents.

## Limitations
- Image-only (scanned) PDFs are rejected because OCR is not implemented.
- Text inside images or charts is not read.
- Only the top-5 chunks are used, so "summarize the whole paper"
  style questions are refused.
- No chat memory: follow-up questions like "and the French one?" do not
  carry the previous context.
- The embedding model is English-focused, so English questions work
  better than Hinglish ones.
- Retrieval can miss relevant passages; verify quotes and numbers.
- Free hosting sleeps when idle, and the Groq free tier has rate limits.

## Testing
See [test-results.md](test-results.md). Tests cover factual questions,
numerical answers, page references, refusal on missing information,
prompt-injection attempt, switching PDFs, scanned PDF, oversized PDF and
missing API key.

## What I learned
- Hugging Face Docker Spaces turned out to be a paid feature, so I moved the deployment to Streamlit Community Cloud (free).
- Pinning dependency versions avoids "works on my laptop" problems.
- Secrets must live in the platform's secret settings, never in Git.
- Input limits (file size, page count, question length) protect a free server.
- Testing refusal cases and PDF switching matters as much as testing correct answers.

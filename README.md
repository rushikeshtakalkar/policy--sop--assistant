---
title: Policy SOP Assistant
emoji: 📄
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Policy & SOP Assistant (Hybrid RAG with citations)

Chroma + BM25 + RRF retrieval, Hugging Face embeddings, session memory, cited answers. FastAPI serves the chat UI at `/`,
so one URL is all you need (no Netlify required).

Files: main.py, config.py, ingestion.py, knowledge_base.py, rag.py, memory.py, index.html, requirements.txt, Dockerfile,
env.example, kb_Acme_Employee_Policy_Handbook.pdf (sample knowledge base).

## Knowledge base
Any file named `kb_*` (.pdf .txt .csv .md) in the repo root is indexed automatically on every start, so the app is never empty,
even if the host wipes its disk. You can also upload more files in the UI.

## Deploy free on Hugging Face Spaces (recommended)
1. huggingface.co -> New Space -> SDK: **Docker** -> Blank -> Public or Private.
2. Add these files to the Space (Files -> Add file -> Upload files). Keep this README.md as is (its header configures the Space).
3. Settings -> Variables and secrets -> New secret: `OPENAI_API_KEY`. Variables (optional): `LLM_MODEL`, `LLM_BASE_URL`.
4. Wait for the build to finish (first build takes a few minutes), then open the Space URL.
Free Spaces sleep after inactivity and wake on the next visit; uploaded files vanish on restart unless you add persistent storage, but `kb_*` files reload automatically.

## Deploy on Railway / Render
Deploy from GitHub (Dockerfile is detected). Set `OPENAI_API_KEY`, add a volume/disk mounted at `/data`, health check `/health`, 1 replica, >= 1 GB RAM.

## Run locally
    pip install -r requirements.txt
    cp env.example .env     # set OPENAI_API_KEY
    uvicorn main:app --reload

## API
POST /upload | POST /ask {"question","session_id"} | GET /health | GET /documents | DELETE /documents/{name} | DELETE /sessions/{id}

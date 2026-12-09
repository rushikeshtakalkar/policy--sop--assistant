"""FastAPI entrypoint: /upload, /ask, /health (+ documents/session helpers) and the chat UI."""
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from config import get_settings
from ingestion import SUPPORTED_EXTENSIONS
from knowledge_base import KnowledgeBase
from rag import Assistant

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")
BASE_DIR = Path(__file__).parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    kb = KnowledgeBase(s)
    app.state.kb, app.state.assistant = kb, Assistant(kb, s)

    # Auto-load knowledge files on every start: any "kb_*" file next to main.py (e.g. kb_policies.pdf)
    # plus anything in DATA_DIR/docs. Keeps the app useful even if the disk is wiped on restart.
    indexed = {d["filename"] for d in kb.list_documents()}
    candidates = sorted(BASE_DIR.glob("kb_*")) + sorted(s.seed_dir.iterdir())
    for p in candidates:
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and p.name not in indexed:
            try:
                kb.ingest_file(p)
            except Exception:
                log.exception("Failed to ingest seed file %s", p.name)
    yield


app = FastAPI(title="Policy & SOP Assistant", version="1.0.0", lifespan=lifespan)
# Allow the UI to be hosted on another domain (e.g. Netlify). Restrict in production:
# CORS_ORIGINS=https://your-site.netlify.app,https://other.example.com
_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"], allow_headers=["*"])



class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/health")
def health(request: Request):
    kb: KnowledgeBase = request.app.state.kb
    a: Assistant = request.app.state.assistant
    return {
        "status": "ok",
        "documents": len(kb.list_documents()),
        "chunks": kb.chunk_count(),
        "embedding_model": get_settings().embedding_model,
        "llm_configured": a.llm_configured,
    }


@app.post("/upload")
def upload(request: Request, files: list[UploadFile] = File(...)):
    s, kb = get_settings(), request.app.state.kb
    results = []
    for f in files:
        name = Path(f.filename or "").name  # strips any path components
        ext = Path(name).suffix.lower()
        if not name or ext not in SUPPORTED_EXTENSIONS:
            results.append({"filename": name or "?", "status": "rejected",
                            "detail": f"Unsupported type. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"})
            continue
        data = f.file.read(s.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > s.max_upload_mb * 1024 * 1024:
            results.append({"filename": name, "status": "rejected", "detail": f"Larger than {s.max_upload_mb} MB"})
            continue
        dest = s.upload_dir / name
        dest.write_bytes(data)
        try:
            n = kb.ingest_file(dest)
            if n == 0:
                results.append({"filename": name, "status": "rejected",
                                "detail": "No extractable text (scanned PDF? run OCR first)."})
            else:
                results.append({"filename": name, "status": "indexed", "chunks": n})
        except Exception as e:
            log.exception("Ingestion failed for %s", name)
            dest.unlink(missing_ok=True)
            results.append({"filename": name, "status": "error", "detail": str(e)})
    return {"results": results, "documents": kb.list_documents()}


@app.post("/ask")
def ask(request: Request, body: AskRequest):
    a: Assistant = request.app.state.assistant
    if not a.llm_configured:
        raise HTTPException(503, "LLM is not configured. Set OPENAI_API_KEY (and optionally LLM_BASE_URL).")
    if request.app.state.kb.chunk_count() == 0:
        raise HTTPException(409, "The knowledge base is empty. Upload documents first.")
    try:
        return a.ask(body.session_id or str(uuid.uuid4()), body.question.strip())
    except Exception as e:
        log.exception("Ask failed")
        raise HTTPException(502, f"Upstream LLM error: {type(e).__name__}") from e


@app.get("/documents")
def documents(request: Request):
    return {"documents": request.app.state.kb.list_documents()}


@app.delete("/documents/{filename}")
def delete_document(request: Request, filename: str):
    filename = Path(filename).name
    request.app.state.kb.delete_document(filename)
    (get_settings().upload_dir / filename).unlink(missing_ok=True)
    return {"deleted": filename}


@app.delete("/sessions/{session_id}")
def reset_session(request: Request, session_id: str):
    request.app.state.assistant.memory.clear(session_id)
    return {"cleared": session_id}

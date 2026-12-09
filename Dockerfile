FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf \
    PERSIST_DIR=/data/chroma \
    DATA_DIR=/data

WORKDIR /srv

# CPU-only torch keeps the image much smaller.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding model into the image (outside /data, so a mounted volume never hides it).
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL}
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"

COPY . .

# Writable for any runtime user (Hugging Face Spaces runs as UID 1000; Railway/Render run as root).
RUN mkdir -p /data && chmod -R 777 /data /opt/hf /srv

EXPOSE 7860
# One worker on purpose: Chroma's on-disk index and session memory are per-process.
# PORT is injected by Railway/Render; Hugging Face Spaces uses 7860.
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]

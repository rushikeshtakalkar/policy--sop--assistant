"""Persistent vector store (Chroma) + BM25 keyword index with Reciprocal Rank Fusion (hybrid retrieval)."""
import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

from config import Settings
from ingestion import load_and_chunk

log = logging.getLogger("kb")
RRF_K = 60  # standard RRF damping constant


@dataclass
class Retrieved:
    document: Document
    relevance: float  # dense cosine similarity (0..1); 0.0 if only keyword-matched
    fused_score: float


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class KnowledgeBase:
    def __init__(self, settings: Settings):
        self.s = settings
        log.info("Loading embedding model %s", settings.embedding_model)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            encode_kwargs={"normalize_embeddings": True},
        )
        self.store = Chroma(
            collection_name="policies",
            embedding_function=self.embeddings,
            persist_directory=str(settings.persist_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._lock = RLock()
        self._bm25: BM25Okapi | None = None
        self._bm25_docs: list[Document] = []

    # ---------- ingestion ----------
    def ingest_file(self, path: Path) -> int:
        """(Re)index one file. Re-uploading a file with the same name replaces its old chunks."""
        chunks = load_and_chunk(path, self.s.chunk_size, self.s.chunk_overlap)
        with self._lock:
            self.store._collection.delete(where={"source_filename": path.name})
            for i in range(0, len(chunks), 500):
                batch = chunks[i:i + 500]
                self.store.add_documents(batch, ids=[c.metadata["chunk_id"] for c in batch])
            self._bm25 = None  # invalidate keyword index
        log.info("Indexed %s -> %d chunks", path.name, len(chunks))
        return len(chunks)

    def delete_document(self, filename: str) -> None:
        with self._lock:
            self.store._collection.delete(where={"source_filename": filename})
            self._bm25 = None

    def list_documents(self) -> list[dict]:
        with self._lock:
            metas = self.store.get(include=["metadatas"])["metadatas"] or []
        counts = Counter(m["source_filename"] for m in metas)
        return [{"filename": name, "chunks": n} for name, n in sorted(counts.items())]

    def chunk_count(self) -> int:
        return self.store._collection.count()

    # ---------- retrieval ----------
    def _ensure_bm25(self) -> None:
        if self._bm25 is not None:
            return
        data = self.store.get(include=["documents", "metadatas"])
        self._bm25_docs = [Document(page_content=t, metadata=m) for t, m in zip(data["documents"], data["metadatas"])]
        self._bm25 = BM25Okapi([_tokenize(d.page_content) for d in self._bm25_docs]) if self._bm25_docs else None

    def search(self, query: str, k: int | None = None) -> list[Retrieved]:
        """Dense (semantic) + sparse (BM25) retrieval merged with Reciprocal Rank Fusion."""
        k = k or self.s.top_k
        cand = self.s.candidate_k
        with self._lock:
            if self.chunk_count() == 0:
                return []
            dense = self.store.similarity_search_with_score(query, k=cand)  # (doc, cosine distance)
            self._ensure_bm25()
            sparse: list[Document] = []
            if self._bm25:
                scores = self._bm25.get_scores(_tokenize(query))
                top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:cand]
                sparse = [self._bm25_docs[i] for i in top if scores[i] > 0]

        fused: dict[str, float] = {}
        docs: dict[str, Document] = {}
        relevance: dict[str, float] = {}
        for rank, (doc, distance) in enumerate(dense):
            cid = doc.metadata["chunk_id"]
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
            docs[cid], relevance[cid] = doc, max(0.0, 1.0 - float(distance))
        for rank, doc in enumerate(sparse):
            cid = doc.metadata["chunk_id"]
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
            docs.setdefault(cid, doc)

        ranked = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Retrieved(docs[c], relevance.get(c, 0.0), fused[c]) for c in ranked]

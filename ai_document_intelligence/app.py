"""
AI Document Intelligence System
FastAPI backend for semantic document retrieval using LangChain and FAISS.
"""

import os
import time
import logging
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS as LangchainFAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline as hf_pipeline

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Document Intelligence System",
    description="Semantic search and Q&A over enterprise documents using LangChain and FAISS.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Constants ─────────────────────────────────────────────────────────────────
UPLOAD_DIR = Path("uploads")
INDEX_DIR  = Path("faiss_index")
UPLOAD_DIR.mkdir(exist_ok=True)
INDEX_DIR.mkdir(exist_ok=True)

CHUNK_SIZE    = 512
CHUNK_OVERLAP = 64
TOP_K_RESULTS = 5

# ── Embedding model (local, no API key needed) ────────────────────────────────
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── Global state ──────────────────────────────────────────────────────────────
vector_store: Optional[LangchainFAISS] = None
embeddings   = None
qa_chain     = None


# ── Pydantic schemas ──────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    top_k: int = TOP_K_RESULTS


class QueryResponse(BaseModel):
    query: str
    answer: str
    source_chunks: List[str]
    retrieval_time_ms: float
    chunks_searched: int


class IngestResponse(BaseModel):
    filename: str
    chunks_created: int
    index_size: int
    message: str


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    total_vectors: int


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_embeddings():
    """Lazy-load embedding model once."""
    global embeddings
    if embeddings is None:
        logger.info("Loading embedding model: %s", EMBED_MODEL)
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return embeddings


def get_vector_store() -> LangchainFAISS:
    """Load or return the FAISS vector store."""
    global vector_store
    index_path = INDEX_DIR / "index.faiss"
    if vector_store is None and index_path.exists():
        logger.info("Loading existing FAISS index from disk.")
        vector_store = LangchainFAISS.load_local(
            str(INDEX_DIR),
            get_embeddings(),
            allow_dangerous_deserialization=True,
        )
    return vector_store


def load_and_split(file_path: Path) -> list:
    """Load a PDF or text file and split into chunks."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(file_path))
    elif suffix in (".txt", ".md"):
        loader = TextLoader(str(file_path))
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def build_qa_chain(store: LangchainFAISS):
    """Build a simple retrieval QA chain using a local summarizer."""
    global qa_chain

    # Use a lightweight local model — no external API calls
    summarizer = hf_pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_new_tokens=256,
        do_sample=False,
    )
    llm = HuggingFacePipeline(pipeline=summarizer)

    prompt_template = """
Use the following context to answer the question accurately and concisely.
If the answer is not in the context, say "Not found in documents."

Context:
{context}

Question: {question}

Answer:""".strip()

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"],
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=store.as_retriever(search_kwargs={"k": TOP_K_RESULTS}),
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )
    return qa_chain


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health():
    store = get_vector_store()
    total = store.index.ntotal if store else 0
    return HealthResponse(
        status="ok",
        index_loaded=store is not None,
        total_vectors=total,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    """
    Upload a PDF or text file. Splits it into chunks,
    embeds each chunk, and stores in the FAISS index.
    """
    global vector_store

    allowed = {".pdf", ".txt", ".md"}
    suffix  = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {allowed}",
        )

    # Save to disk
    dest = UPLOAD_DIR / file.filename
    content = await file.read()
    dest.write_bytes(content)
    logger.info("Saved upload: %s (%d bytes)", dest, len(content))

    # Load + split
    try:
        chunks = load_and_split(dest)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if not chunks:
        raise HTTPException(status_code=422, detail="No text could be extracted.")

    emb = get_embeddings()

    # Add to existing index or create new one
    if vector_store is None:
        vector_store = LangchainFAISS.from_documents(chunks, emb)
    else:
        vector_store.add_documents(chunks)

    vector_store.save_local(str(INDEX_DIR))
    logger.info("Index saved. Total vectors: %d", vector_store.index.ntotal)

    return IngestResponse(
        filename=file.filename,
        chunks_created=len(chunks),
        index_size=vector_store.index.ntotal,
        message="Document ingested and indexed successfully.",
    )


@app.post("/query", response_model=QueryResponse)
def query_documents(body: QueryRequest):
    """
    Semantic search: embeds the query, performs approximate nearest-neighbour
    search in FAISS, and returns the top-k matching chunks plus a generated answer.
    """
    store = get_vector_store()
    if store is None:
        raise HTTPException(
            status_code=404,
            detail="No documents indexed yet. Call /ingest first.",
        )

    t0 = time.perf_counter()

    # Retrieve relevant chunks
    docs_with_scores = store.similarity_search_with_score(
        body.query, k=body.top_k
    )
    retrieval_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "Query '%s' retrieved %d chunks in %.1f ms",
        body.query, len(docs_with_scores), retrieval_ms,
    )

    source_chunks = [doc.page_content for doc, _ in docs_with_scores]

    # Generate answer with QA chain
    global qa_chain
    if qa_chain is None:
        qa_chain = build_qa_chain(store)

    result = qa_chain.invoke({"query": body.query})
    answer = result.get("result", "").strip() or "No answer generated."

    return QueryResponse(
        query=body.query,
        answer=answer,
        source_chunks=source_chunks,
        retrieval_time_ms=round(retrieval_ms, 2),
        chunks_searched=store.index.ntotal,
    )


@app.get("/search", response_model=QueryResponse)
def search_documents(
    q: str = Query(..., description="Search query"),
    top_k: int = Query(TOP_K_RESULTS, ge=1, le=20),
):
    """GET endpoint for quick semantic search without answer generation."""
    store = get_vector_store()
    if store is None:
        raise HTTPException(status_code=404, detail="No documents indexed yet.")

    t0 = time.perf_counter()
    docs_with_scores = store.similarity_search_with_score(q, k=top_k)
    retrieval_ms = (time.perf_counter() - t0) * 1000

    source_chunks = [doc.page_content for doc, _ in docs_with_scores]
    answer = source_chunks[0] if source_chunks else "No results found."

    return QueryResponse(
        query=q,
        answer=answer,
        source_chunks=source_chunks,
        retrieval_time_ms=round(retrieval_ms, 2),
        chunks_searched=store.index.ntotal,
    )


@app.delete("/index")
def clear_index():
    """Clear the FAISS index and all uploaded documents."""
    global vector_store, qa_chain
    import shutil
    shutil.rmtree(str(INDEX_DIR), ignore_errors=True)
    shutil.rmtree(str(UPLOAD_DIR), ignore_errors=True)
    INDEX_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(exist_ok=True)
    vector_store = None
    qa_chain = None
    return {"message": "Index and uploads cleared."}


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

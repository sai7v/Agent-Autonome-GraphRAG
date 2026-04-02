"""
FastAPI Main Application
REST API endpoints for the GraphRAG system.
"""

import os
import sys
import json
import shutil
import asyncio
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.config import settings
from backend.pdf_processor import process_pdf
from backend.vector_store import add_chunks, delete_collection, search as vector_search
from backend.graph_builder import (
    build_knowledge_graph,
    load_graph,
    delete_graph,
    get_graph_stats,
    generate_graph_visualization,
)
from backend.rag_engine import basic_rag, graph_rag, compare_rag


# --- App Setup ---
app = FastAPI(
    title="GraphRAG — Knowledge Graph RAG System",
    description="Upload documents, build knowledge graphs, and chat with your data using Basic RAG or GraphRAG.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
app.mount("/static", StaticFiles(directory=str(settings.FRONTEND_DIR)), name="static")


# --- Data Models ---
class ChatRequest(BaseModel):
    doc_id: str
    question: str
    mode: str = "graph"  # "basic", "graph", or "compare"


class DocumentInfo(BaseModel):
    doc_id: str
    doc_name: str
    total_pages: int
    total_chunks: int
    graph_nodes: int
    graph_edges: int


# --- In-memory document registry ---
# In production, use a database. For a portfolio demo, this is fine.
documents_registry: dict[str, DocumentInfo] = {}

# Load existing documents from disk on startup
REGISTRY_PATH = settings.DATA_DIR / "registry.json"


def save_registry():
    """Save document registry to disk."""
    data = {doc_id: info.model_dump() for doc_id, info in documents_registry.items()}
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_registry():
    """Load document registry from disk."""
    global documents_registry
    if REGISTRY_PATH.exists():
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        documents_registry = {
            doc_id: DocumentInfo(**info) for doc_id, info in data.items()
        }


@app.on_event("startup")
async def startup():
    """Initialize on startup."""
    settings.setup_dirs()
    load_registry()
    print(f"[GraphRAG] Server started. {len(documents_registry)} documents loaded.", flush=True)

@app.on_event("shutdown")
async def shutdown():
    """Cleanup resources on shutdown."""
    print("[GraphRAG] Server shutting down... Starting 3s grace timer to purge zombies.", flush=True)
    # Guarantee that no background zombie threads remain after Uvicorn stops.
    import threading
    import time
    def force_exit():
        time.sleep(3)
        os._exit(0)
    threading.Thread(target=force_exit, daemon=True).start()


# --- Routes ---

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the main frontend page."""
    index_path = settings.FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(str(index_path))


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF document.
    Pipeline: Parse PDF → Smart Chunk → Embed in ChromaDB → Build Knowledge Graph
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Save the uploaded file
    file_path = settings.UPLOAD_DIR / file.filename
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        # 1. Process PDF → extract text and chunk
        print(f"[Upload] Processing {file.filename}...", flush=True)
        doc = await asyncio.to_thread(process_pdf, file_path, file.filename)
        print(f"[Upload] Extracted {len(doc.chunks)} chunks from {doc.total_pages} pages.", flush=True)

        # 2. Embed chunks in vector store
        print(f"[Upload] Embedding chunks...", flush=True)
        num_added = await asyncio.to_thread(add_chunks, doc.doc_id, doc.chunks)
        print(f"[Upload] Added {num_added} chunks to vector store.", flush=True)

        # 3. Build knowledge graph
        print(f"[Upload] Building knowledge graph (this takes several minutes)...", flush=True)
        G = await build_knowledge_graph(doc.chunks, doc.doc_id)
        stats = get_graph_stats(G)
        print(f"[Upload] Graph built: {stats['nodes']} nodes, {stats['edges']} edges.", flush=True)

        # 4. Generate graph visualization
        print(f"[Upload] Generating graph visualization...", flush=True)
        await asyncio.to_thread(generate_graph_visualization, G, doc.doc_id)

        # 5. Register document
        doc_info = DocumentInfo(
            doc_id=doc.doc_id,
            doc_name=doc.doc_name,
            total_pages=doc.total_pages,
            total_chunks=len(doc.chunks),
            graph_nodes=stats["nodes"],
            graph_edges=stats["edges"],
        )
        documents_registry[doc.doc_id] = doc_info
        save_registry()

        return {
            "status": "success",
            "message": f"Document '{file.filename}' processed successfully.",
            "document": doc_info.model_dump(),
            "graph_stats": stats,
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        # Don't delete the uploaded file — partial data may have been created
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")


@app.get("/api/documents")
async def list_documents():
    """List all uploaded documents."""
    return {
        "documents": [info.model_dump() for info in documents_registry.values()]
    }


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document and all its data."""
    if doc_id not in documents_registry:
        raise HTTPException(status_code=404, detail="Document not found")

    doc_info = documents_registry[doc_id]

    # Delete from vector store
    delete_collection(doc_id)

    # Delete graph
    delete_graph(doc_id)

    # Delete uploaded PDF
    pdf_path = settings.UPLOAD_DIR / doc_info.doc_name
    if pdf_path.exists():
        pdf_path.unlink()

    # Remove from registry
    del documents_registry[doc_id]
    save_registry()

    return {"status": "success", "message": f"Document '{doc_info.doc_name}' deleted."}


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """
    Chat with a document using RAG.
    Modes: "basic" (vector only), "graph" (GraphRAG), "compare" (both).
    """
    if request.doc_id not in documents_registry:
        raise HTTPException(status_code=404, detail="Document not found. Please upload a document first.")

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        if request.mode == "basic":
            result = await basic_rag(request.doc_id, request.question)
        elif request.mode == "graph":
            result = await graph_rag(request.doc_id, request.question)
        elif request.mode == "compare":
            result = await compare_rag(request.doc_id, request.question)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown mode: {request.mode}")

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")


@app.get("/api/graph/{doc_id}")
async def get_graph_viz(doc_id: str):
    """Get the interactive graph visualization HTML."""
    if doc_id not in documents_registry:
        raise HTTPException(status_code=404, detail="Document not found")

    viz_path = settings.GRAPH_DIR / f"{doc_id}_viz.html"
    if not viz_path.exists():
        # Try to regenerate
        G = load_graph(doc_id)
        if G is None:
            raise HTTPException(status_code=404, detail="Knowledge graph not found")
        generate_graph_visualization(G, doc_id)

    # Read and sanitize HTML
    with open(viz_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    html_content = html_content.replace('lib/bindings/utils.js', 'data:text/javascript,')
    # Always inject border fix to override vis.js default 'border: 1px solid lightgray'
    border_fix = '<style>body, html { margin: 0; padding: 0; height: 100%; } .card { border: none !important; border-radius: 0 !important; background: transparent !important; margin: 0 !important; padding: 0 !important; } .card-body { padding: 0 !important; } #mynetwork, .vis-network, div.vis-network, #mynetwork > div { border: none !important; outline: none !important; box-shadow: none !important; } canvas { border: none !important; outline: none !important; }</style>'
    html_content = html_content.replace('</head>', border_fix + '</head>')
    return HTMLResponse(content=html_content)


@app.get("/api/graph/{doc_id}/stats")
async def get_graph_statistics(doc_id: str):
    """Get knowledge graph statistics."""
    if doc_id not in documents_registry:
        raise HTTPException(status_code=404, detail="Document not found")

    G = load_graph(doc_id)
    if G is None:
        raise HTTPException(status_code=404, detail="Knowledge graph not found")

    stats = get_graph_stats(G)
    return stats

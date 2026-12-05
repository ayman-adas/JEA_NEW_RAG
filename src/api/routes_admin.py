import logging
import os
import threading
from pathlib import Path
from typing import List

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.api.dependencies import verify_admin_key
from src.cache_db.document_registry import DocumentRegistry
from src.cache_db.semantic_cache import get_cache
from src.cache_db.ticket_registry import ticket_registry
from src.config import NEW_UPLOADS_DIR, PARSED_OUTPUT_DIR, PDFS_DIR, TEXTS_DIR

logger = logging.getLogger("routes_admin")

router = APIRouter()
registry = DocumentRegistry()
semantic_cache = get_cache()  # the same instance the chat engine uses

# The ingestion pipeline is heavy (it constructs a Chroma client and the BGE-M3
# embedder). It is built lazily on first admin mutation so importing the API —
# and therefore the integration test suite / OpenAPI docs — never requires a
# working vector DB or the DL stack.
_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from src.kb_ingestor.ingestion import IngestionPipeline
        _pipeline = IngestionPipeline()
    return _pipeline


class ReingestRequest(BaseModel):
    files: List[str]
    reingest_all: bool = False


MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))

# Ingestion jobs share one pipeline (Chroma + BM25); run them one at a time.
_ingest_lock = threading.Lock()


def process_file_background(file_path: Path):
    """Ingest one file, then register it so it shows up in (and can be removed from) the admin list.

    The cache is invalidated by the knowledge-base version bump that happens
    when indexing FINISHES (see ``ChromaIndexer.index_chunks``), so no stale
    answer can be re-cached while the file is still being processed.
    """
    try:
        with _ingest_lock:
            logger.info("Starting processing for %s", file_path)
            pipeline = get_pipeline()
            # Drop the old chunks first so a shorter re-ingested document leaves nothing behind.
            prefix = "pdf_" if file_path.suffix.lower() == ".pdf" else "text_"
            pipeline.indexer.delete_document_chunks(f"{prefix}{file_path.stem}")
            result = pipeline.process_file(file_path)
            registry.register_document(result["document"], file_path, status="active")
            logger.info("Finished processing for %s", file_path)
    except Exception as e:
        logger.error("Failed processing %s: %s", file_path, e)

@router.post("/files/upload", dependencies=[Depends(verify_admin_key)], status_code=202)
async def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    clean_filename = Path(file.filename).name
    ext = clean_filename.lower().split('.')[-1]
    if ext not in ['pdf', 'txt', 'md']:
        raise HTTPException(status_code=400, detail="Unsupported file format. Only PDF, TXT, MD allowed.")

    save_dir = NEW_UPLOADS_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    file_path = save_dir / clean_filename

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    try:
        with open(file_path, "wb") as buffer:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_MB} MB")
                buffer.write(chunk)
    except HTTPException:
        file_path.unlink(missing_ok=True)  # do not keep a partial upload
        raise
    except Exception as e:
        logger.error("Could not save upload %s: %s", clean_filename, e)
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="Could not save the file")

    background_tasks.add_task(process_file_background, file_path)
    return {"status": "processing_started", "filename": clean_filename, "message": "File uploaded and background processing started."}


@router.delete("/files/{filename}", dependencies=[Depends(verify_admin_key)])
async def delete_file(filename: str):
    try:
        docs = registry.list_documents()
        doc = next((d for d in docs if d["source_id"] == filename), None)
        if not doc:
            raise HTTPException(status_code=404, detail="File not found in knowledge base.")

        # Removes the chunks from Chroma AND BM25 and bumps the KB version (cache invalidation).
        get_pipeline().indexer.delete_document_chunks(filename)
        registry.update_status(filename, "excluded")
        return {"status": "success", "message": f"File '{filename}' successfully removed from the knowledge base."}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete file: {e}")

@router.post("/files/re-ingest", dependencies=[Depends(verify_admin_key)], status_code=202)
async def reingest_files(req: ReingestRequest, background_tasks: BackgroundTasks):
    directories_to_scan = [PDFS_DIR, TEXTS_DIR, PARSED_OUTPUT_DIR, NEW_UPLOADS_DIR]
    files_to_process = []

    # The admin page sends source ids; accept those as well as plain file names.
    wanted = set(req.files)
    for d in registry.list_documents():
        if d["source_id"] in wanted:
            wanted.add(Path(d["file_path"]).name)

    for d in directories_to_scan:
        if d.exists():
            for filepath in d.iterdir():
                if filepath.is_file() and (req.reingest_all or filepath.name in wanted):
                    files_to_process.append(filepath)

    if not files_to_process:
        raise HTTPException(status_code=404, detail="No matching files found in data directories.")

    for filepath in files_to_process:
        background_tasks.add_task(process_file_background, filepath)

    return {
        "status": "processing_started",
        "files_queued": len(files_to_process),
        "filenames": [f.name for f in files_to_process]
    }

@router.get("/files", dependencies=[Depends(verify_admin_key)])
async def list_files():
    try:
        docs = registry.list_documents()
        return {"documents": docs, "count": len(docs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list documents: {e}")


# ─── Ticket Management (for JEA Backend KbRagProvider) ──────────────────────────

class UpdateTicketStatusRequest(BaseModel):
    status: str


@router.get("/tickets", dependencies=[Depends(verify_admin_key)])
async def list_tickets(status: str = None):
    try:
        tickets = ticket_registry.list_tickets(status=status)
        return {"tickets": tickets, "count": len(tickets)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list tickets: {e}")


@router.get("/tickets/{ticket_id}", dependencies=[Depends(verify_admin_key)])
async def get_ticket(ticket_id: int):
    ticket = ticket_registry.get_ticket(ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return ticket


@router.post("/tickets/{ticket_id}/status", dependencies=[Depends(verify_admin_key)])
async def update_ticket_status(ticket_id: int, req: UpdateTicketStatusRequest):
    updated = ticket_registry.update_status(ticket_id, req.status)
    if not updated:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return {"status": "success", "ticket_id": ticket_id, "new_status": req.status}


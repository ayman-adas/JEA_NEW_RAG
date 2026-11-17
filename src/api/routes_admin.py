import logging
import shutil
import threading
from pathlib import Path
from typing import List

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.api.dependencies import verify_admin_key
from src.cache_db.document_registry import DocumentRegistry
from src.cache_db.semantic_cache import get_cache
from src.cache_db.ticket_registry import ticket_registry
from src.config import NEW_UPLOADS_DIR, PDFS_DIR, TEXTS_DIR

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
            # The knowledge base is data/texts: keep uploaded Markdown/text there so a full
            # re-index includes it (PDFs are converted and copied there by process_file).
            if file_path.suffix.lower() in (".md", ".txt") and file_path.parent.resolve() != TEXTS_DIR.resolve():
                target = TEXTS_DIR / file_path.name
                shutil.copy2(file_path, target)
                file_path = target
            result = pipeline.process_file(file_path)
            registry.register_document(result["document"], file_path, status="active")
            if result.get("pages_to_review"):
                logger.warning("%s ingested; pages %s need a human check against the PDF",
                               file_path.name, result["pages_to_review"])
            logger.info("Finished processing for %s", file_path)
    except Exception as e:
        logger.error("Failed processing %s: %s", file_path, e)

@router.post("/files/upload", dependencies=[Depends(verify_admin_key)], status_code=202)
async def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    clean_filename = Path(file.filename).name
    ext = clean_filename.lower().split('.')[-1]
    if ext not in ['pdf', 'txt', 'md', 'xlsx', 'xlsm', 'xls', 'csv']:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Only PDF, TXT, MD, XLSX, XLS, CSV allowed.",
        )

    save_dir = NEW_UPLOADS_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    file_path = save_dir / clean_filename

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not save file: {e}")

    background_tasks.add_task(process_file_background, file_path)
    return {"status": "processing_started", "filename": clean_filename, "message": "File uploaded and background processing started."}


@router.delete("/files/{filename}", dependencies=[Depends(verify_admin_key)])
async def delete_file(filename: str):
    try:
        docs = registry.list_documents()
        doc = next(
            (d for d in docs if d["source_id"] == filename or d.get("file_name") == filename),
            None,
        )
        if not doc:
            raise HTTPException(status_code=404, detail="File not found in knowledge base.")

        target_source_id = doc["source_id"]
        # Removes the chunks from Chroma AND BM25 and bumps the KB version (cache invalidation).
        pipeline = get_pipeline()
        pipeline.indexer.delete_document_chunks(target_source_id)
        pipeline.catalog.remove(target_source_id)
        registry.update_status(target_source_id, "excluded")
        # Move the text out of the knowledge base so a full re-index does not bring it back.
        kb_file = TEXTS_DIR / Path(doc.get("file_name") or "").name
        if kb_file.is_file():
            excluded_dir = TEXTS_DIR.parent / "excluded"
            excluded_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(kb_file), str(excluded_dir / kb_file.name))
        return {"status": "success", "message": f"File '{filename}' successfully removed from the knowledge base."}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete file: {e}")

@router.post("/files/re-ingest", dependencies=[Depends(verify_admin_key)], status_code=202)
async def reingest_files(req: ReingestRequest, background_tasks: BackgroundTasks):
    directories_to_scan = [TEXTS_DIR, PDFS_DIR, NEW_UPLOADS_DIR]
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


# ─── Periodic Cron Maintenance Endpoints ─────────────────────────────────────

@router.get("/cron/status", dependencies=[Depends(verify_admin_key)])
async def get_cron_status():
    """Retrieve health and execution status of all core periodic tasks."""
    try:
        from src.core.cronjob import get_cron_scheduler
        return get_cron_scheduler().get_status()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch cron status: {e}")


@router.post("/cron/run/{task_name}", dependencies=[Depends(verify_admin_key)])
async def run_cron_task(task_name: str, background_tasks: BackgroundTasks):
    """Trigger a specific periodic task immediately in the background."""
    from src.core.cronjob import get_cron_scheduler
    scheduler = get_cron_scheduler()
    if task_name not in scheduler.tasks:
        raise HTTPException(
            status_code=404,
            detail=f"Task '{task_name}' not found. Available: {list(scheduler.tasks.keys())}",
        )
    background_tasks.add_task(scheduler.run_task, task_name)
    return {"status": "queued", "task": task_name}


@router.post("/cron/run-all", dependencies=[Depends(verify_admin_key)])
async def run_all_cron_tasks(background_tasks: BackgroundTasks):
    """Trigger all periodic maintenance tasks in the background."""
    from src.core.cronjob import get_cron_scheduler
    scheduler = get_cron_scheduler()
    background_tasks.add_task(scheduler.run_all)
    return {"status": "queued", "tasks": list(scheduler.tasks.keys())}



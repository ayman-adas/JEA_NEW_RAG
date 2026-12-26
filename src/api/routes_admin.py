import logging
import os
import shutil
import threading
from pathlib import Path
from typing import List

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50") or "50")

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


# Ingestion jobs share one pipeline (Chroma + BM25); serialize across BOTH threads and worker processes.
_ingest_lock = threading.Lock()


def _cross_process_ingest_lock():
    """Context manager combining an in-process threading lock with an OS file lock."""
    from contextlib import contextmanager
    import os
    from src.config import STORAGE_DIR

    @contextmanager
    def _ctx():
        lock_path = STORAGE_DIR / ".ingest.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with _ingest_lock:
            fh = open(lock_path, "a+b")
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                try:
                    if os.name == "nt":
                        import msvcrt
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                finally:
                    fh.close()

    return _ctx()


def process_file_background(file_path: Path):
    """Ingest one file, then register it so it shows up in (and can be removed from) the admin list.

    The cache is invalidated by the knowledge-base version bump that happens
    when indexing FINISHES (see ``ChromaIndexer.index_chunks``), so no stale
    answer can be re-cached while the file is still being processed.
    """
    try:
        with _cross_process_ingest_lock():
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
    if not clean_filename or clean_filename in (".", "..") or "\0" in clean_filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    ext = clean_filename.lower().split('.')[-1]
    if ext not in ['pdf', 'txt', 'md', 'xlsx', 'xlsm', 'xls', 'csv']:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Only PDF, TXT, MD, XLSX, XLS, CSV allowed.",
        )

    save_dir = NEW_UPLOADS_DIR.resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    file_path = (save_dir / clean_filename).resolve()
    if file_path.parent != save_dir:
        raise HTTPException(status_code=400, detail="Invalid upload path")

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
        file_path.unlink(missing_ok=True)
        raise
    except Exception as e:
        logger.error("Could not save upload %s: %s", clean_filename, e)
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="Could not save the file")

    background_tasks.add_task(process_file_background, file_path)
    from src.monitoring.audit_logger import audit_log
    audit_log("admin.file_upload", category="admin", outcome="success", actor="admin",
              details={"filename": clean_filename, "bytes": written})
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
        from src.monitoring.audit_logger import audit_log
        audit_log("admin.file_delete", category="admin", severity="warning", outcome="success", actor="admin",
                  details={"source_id": target_source_id, "filename": filename})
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


# ─── Adaptive RAG Learning Loop (Review Queue & Dialect Dictionary) ──────────

class ResolveReviewRequest(BaseModel):
    status: str = "resolved"
    admin_notes: str = ""


class DialectEntryRequest(BaseModel):
    original_phrase: str
    msa_rewrite: str
    approved: bool = True


class ApproveDialectRequest(BaseModel):
    approved: bool = True


@router.get("/learning/stats", dependencies=[Depends(verify_admin_key)])
async def get_learning_stats():
    """Summary counts for user feedback, learned dialect dictionary, and review queue."""
    from src.cache_db.feedback_store import get_feedback_store
    return get_feedback_store().get_stats()


@router.get("/review-queue", dependencies=[Depends(verify_admin_key)])
async def list_review_queue(status: str = "pending", limit: int = 100):
    """List declined (not_found / out_of_scope) and low-rated questions awaiting admin review."""
    from src.cache_db.feedback_store import get_feedback_store
    safe_limit = max(1, min(int(limit), 500))
    items = get_feedback_store().list_review_queue(status=status, limit=safe_limit)
    return {"items": items, "count": len(items), "status": status}


@router.post("/review-queue/{item_id}/resolve", dependencies=[Depends(verify_admin_key)])
async def resolve_review_item(item_id: int, req: ResolveReviewRequest):
    """Mark a review queue item as resolved or dismissed."""
    if req.status not in ("pending", "resolved", "dismissed"):
        raise HTTPException(status_code=400, detail="status must be one of: pending, resolved, dismissed")
    from src.cache_db.feedback_store import get_feedback_store
    ok = get_feedback_store().resolve_review_item(item_id, status=req.status, admin_notes=req.admin_notes)
    if not ok:
        raise HTTPException(status_code=404, detail="Review item not found")
    from src.monitoring.audit_logger import audit_log
    audit_log("admin.review_resolve", category="admin", outcome="success", actor="admin",
              details={"item_id": item_id, "new_status": req.status})
    return {"status": "success", "item_id": item_id, "new_status": req.status}


@router.get("/dialect-dictionary", dependencies=[Depends(verify_admin_key)])
async def list_dialect_dictionary(approved_only: bool = False, limit: int = 200):
    """List learned and admin-approved dialect -> MSA rewrites."""
    from src.cache_db.feedback_store import get_feedback_store
    safe_limit = max(1, min(int(limit), 500))
    entries = get_feedback_store().list_dialect_entries(approved_only=approved_only, limit=safe_limit)
    return {"entries": entries, "count": len(entries)}


@router.post("/dialect-dictionary", dependencies=[Depends(verify_admin_key)])
async def upsert_dialect_entry(req: DialectEntryRequest):
    """Add or update a dialect -> MSA rewrite pair."""
    from src.cache_db.feedback_store import get_feedback_store
    entry = get_feedback_store().record_dialect_rewrite(
        req.original_phrase, req.msa_rewrite, approved=req.approved
    )
    if not entry:
        raise HTTPException(status_code=400, detail="original_phrase and distinct msa_rewrite are required")
    return {"status": "success", "entry": entry}


@router.post("/dialect-dictionary/{entry_id}/approve", dependencies=[Depends(verify_admin_key)])
async def approve_dialect_entry(entry_id: int, req: ApproveDialectRequest):
    """Approve or unapprove a learned dialect rewrite for live lookup."""
    from src.cache_db.feedback_store import get_feedback_store
    ok = get_feedback_store().approve_dialect_entry(entry_id, approved=req.approved)
    if not ok:
        raise HTTPException(status_code=404, detail="Dialect entry not found")
    return {"status": "success", "entry_id": entry_id, "approved": req.approved}


@router.delete("/dialect-dictionary/{entry_id}", dependencies=[Depends(verify_admin_key)])
async def delete_dialect_entry(entry_id: int):
    """Delete a dialect dictionary entry."""
    from src.cache_db.feedback_store import get_feedback_store
    ok = get_feedback_store().delete_dialect_entry(entry_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Dialect entry not found")
    from src.monitoring.audit_logger import audit_log
    audit_log("admin.dialect_delete", category="admin", outcome="success", actor="admin",
              details={"entry_id": entry_id})
    return {"status": "success", "entry_id": entry_id}


# ─── Security & Admin Audit Logs Endpoint ────────────────────────────────────

@router.get("/system-status", dependencies=[Depends(verify_admin_key)])
async def get_system_status():
    """Operational dependencies at a glance: LLM + fallback, upstream circuit, ticket outbox."""
    status = {}
    try:
        from src.llm import get_llm

        llm = get_llm()
        status["llm"] = {
            "configured": bool(llm.configured),
            "model": getattr(llm, "model", ""),
            "fallbacks_configured": len(getattr(llm, "_fallback_configs", []) or []),
        }
    except Exception as exc:  # noqa: BLE001
        status["llm"] = {"configured": False, "error": str(exc)}
    try:
        from src.services.jea_user_query_service import UPSTREAM_BREAKER

        status["jea_upstream"] = UPSTREAM_BREAKER.state()
    except Exception as exc:  # noqa: BLE001
        status["jea_upstream"] = {"error": str(exc)}
    status["ticket_outbox"] = ticket_registry.count_by_sync_state()
    try:
        from src.assistant.flows import NEEDS_CONFIRMATION, get_flow_library

        flows = get_flow_library().book.flows
        status["scenarios"] = {
            "awaiting_guild_confirmation": sum(
                1 for f in flows if f.kind == "dialogue" and f.status == NEEDS_CONFIRMATION
            ),
        }
    except Exception as exc:  # noqa: BLE001
        status["scenarios"] = {"error": str(exc)}
    return status


@router.get("/audit-logs", dependencies=[Depends(verify_admin_key)])
async def get_audit_logs(
    limit: int = 100,
    category: str = "",
    outcome: str = "",
):
    """Return newest PII-masked audit log entries from data/logs/audit.jsonl."""
    from src.monitoring.audit_logger import get_audit_logger
    safe_limit = max(1, min(int(limit), 500))
    entries = get_audit_logger().read_recent(
        limit=safe_limit,
        category=category.strip() or None,
        outcome=outcome.strip() or None,
    )
    return {"entries": entries, "count": len(entries)}



"""Core periodic cron job manager and background scheduler for JEA RAG Chatbot.

Provides automated, recurring maintenance tasks to keep the RAG system healthy,
consistent, and performant:
1. Dense ⇄ Sparse index reconciliation (ChromaDB ⇄ BM25 sync).
2. Semantic cache cleanup and stale corpus invalidation.
3. Periodic system health and corpus telemetry probes.
4. Offline / pending support ticket synchronization.
5. Periodic log and artifact cleanup.

Usage:
    - Within FastAPI lifespan:
        from src.core.cronjob import get_cron_scheduler
        await get_cron_scheduler().start()
        ...
        await get_cron_scheduler().stop()

    - As a standalone CLI or OS crontab:
        python -m src.core.cronjob --run-once
        python -m src.core.cronjob --task sync_indexes
        python -m src.core.cronjob --daemon
"""

import argparse
import asyncio
import inspect
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.config import (
    CHUNKING_LOGS_DIR,
    CRON_CACHE_CLEANUP_INTERVAL_SEC,
    CRON_ENABLED,
    CRON_EXTERNAL_SYNC_INTERVAL_SEC,
    CRON_HEALTH_CHECK_INTERVAL_SEC,
    CRON_INDEX_SYNC_INTERVAL_SEC,
    CRON_TICKET_SYNC_INTERVAL_SEC,
    LOGS_DIR,
)

logger = logging.getLogger("core.cronjob")


# ─── Built-in Core Maintenance Tasks ──────────────────────────────────────────


def sync_indexes_task() -> Dict[str, Any]:
    """Reconcile dense (Chroma) and sparse (BM25) indexes so they never drift."""
    try:
        from src.kb_ingestor.ingestion import ChromaIndexer

        indexer = ChromaIndexer()
        report = indexer.sync_indexes()
        logger.info("[Cron] Index reconciliation completed: %s", report)
        return {"status": "ok", "report": report}
    except Exception as exc:  # noqa: BLE001
        logger.error("[Cron] Index reconciliation failed: %s", exc, exc_info=True)
        return {"status": "error", "error": str(exc)}


def cleanup_cache_task() -> Dict[str, Any]:
    """Prune stale semantic cache entries and verify cache health."""
    try:
        from src.cache_db.kb_version import get_kb_version
        from src.cache_db.semantic_cache import get_cache

        cache = get_cache()
        current_version = get_kb_version()

        # Prune entries that do not match current knowledge base version
        dropped = 0
        with cache._lock:
            initial_count = len(cache.entries)
            cache.entries = [
                e for e in cache.entries if e.get("kb_version", 0) == current_version
            ]
            dropped = initial_count - len(cache.entries)
            if dropped > 0:
                cache._rebuild_exact_index()
                cache._save()

        stats = cache.stats()
        logger.info(
            "[Cron] Semantic cache cleanup: dropped %d stale entries. Current entries: %d",
            dropped,
            stats.get("entries", 0),
        )
        return {
            "status": "ok",
            "dropped_stale": dropped,
            "current_entries": stats.get("entries", 0),
            "kb_version": current_version,
        }
    except Exception as exc:  # noqa: BLE001
        logger.error("[Cron] Semantic cache cleanup failed: %s", exc, exc_info=True)
        return {"status": "error", "error": str(exc)}


def check_health_task() -> Dict[str, Any]:
    """Perform periodic liveness and telemetry health probe."""
    try:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        from src.cache_db.document_registry import DocumentRegistry
        from src.config import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR

        client = chromadb.PersistentClient(
            path=str(CHROMA_PERSIST_DIR),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        coll = client.get_or_create_collection(CHROMA_COLLECTION_NAME)
        total_chunks = coll.count()

        registry = DocumentRegistry()
        total_docs = len(registry.list_documents())

        logger.info(
            "[Cron] System health heartbeat: %d documents registered, %d chunks indexed.",
            total_docs,
            total_chunks,
        )
        return {
            "status": "ok",
            "total_documents": total_docs,
            "total_chunks": total_chunks,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as exc:  # noqa: BLE001
        logger.error("[Cron] System health check failed: %s", exc, exc_info=True)
        return {"status": "error", "error": str(exc)}


def sync_tickets_task() -> Dict[str, Any]:
    """Check open or pending support tickets and retry synchronization if needed."""
    try:
        from src.cache_db.ticket_registry import ticket_registry
        from src.config import TICKETING_ENABLED

        if not TICKETING_ENABLED:
            return {"status": "skipped", "reason": "ticketing disabled in configuration"}

        open_tickets = ticket_registry.list_tickets(status="open")
        logger.info("[Cron] Support ticket registry check: %d open tickets found.", len(open_tickets))
        return {
            "status": "ok",
            "open_tickets_count": len(open_tickets),
        }
    except Exception as exc:  # noqa: BLE001
        logger.error("[Cron] Ticket sync check failed: %s", exc, exc_info=True)
        return {"status": "error", "error": str(exc)}


def cleanup_old_logs_task(max_days: int = 14) -> Dict[str, Any]:
    """Clean up old query and execution logs exceeding retention limit."""
    deleted_count = 0
    try:
        now = time.time()
        max_age_sec = max_days * 86400
        target_dirs = [LOGS_DIR, CHUNKING_LOGS_DIR]

        for directory in target_dirs:
            p = Path(directory)
            if not p.exists() or not p.is_dir():
                continue
            for item in p.glob("*.*"):
                if item.is_file() and not item.name.startswith("."):
                    # Check age
                    try:
                        mtime = item.stat().st_mtime
                        if (now - mtime) > max_age_sec:
                            item.unlink(missing_ok=True)
                            deleted_count += 1
                    except OSError:
                        pass

        logger.info("[Cron] Log cleanup completed: %d files pruned.", deleted_count)
        return {"status": "ok", "deleted_files": deleted_count}
    except Exception as exc:  # noqa: BLE001
        logger.error("[Cron] Log cleanup failed: %s", exc)
        return {"status": "error", "error": str(exc)}


def sync_external_knowledge_task() -> Dict[str, Any]:
    """Sync dynamic external datasets (engineering offices, medical directory) from JEA APIs every 24h."""
    try:
        from src.services.jea_sync_service import get_sync_service

        report = get_sync_service().sync_all_if_changed()
        logger.info("[Cron] 24-hour JEA external data sync report: %s", report)
        return report
    except Exception as exc:  # noqa: BLE001
        logger.error("[Cron] External data sync failed: %s", exc, exc_info=True)
        return {"status": "error", "error": str(exc)}



# ─── Task Definition Data Structure ───────────────────────────────────────────


@dataclass
class CronTask:
    name: str
    func: Callable[[], Any]
    interval_sec: int
    description: str = ""
    enabled: bool = True
    last_run: Optional[float] = None
    next_run: Optional[float] = None
    last_status: str = "pending"
    last_error: Optional[str] = None
    last_report: Optional[Dict[str, Any]] = None
    run_count: int = 0

    def should_run(self, now: float) -> bool:
        if not self.enabled:
            return False
        if self.last_run is None:
            return True
        return (now - self.last_run) >= self.interval_sec

    def execute(self) -> Dict[str, Any]:
        """Execute the task synchronously or in threadpool if async."""
        self.last_run = time.time()
        self.next_run = self.last_run + self.interval_sec
        self.run_count += 1
        try:
            if inspect.iscoroutinefunction(self.func):
                result = asyncio.run(self.func())
            else:
                result = self.func()
            self.last_status = "success"
            self.last_error = None
            self.last_report = result if isinstance(result, dict) else {"result": result}
            return self.last_report
        except Exception as exc:  # noqa: BLE001
            self.last_status = "error"
            self.last_error = str(exc)
            self.last_report = {"status": "error", "error": str(exc)}
            logger.exception("Cron task '%s' failed: %s", self.name, exc)
            return self.last_report


# ─── Core Cron Scheduler ───────────────────────────────────────────────────────


class CoreCronScheduler:
    """Asynchronous background cron scheduler for JEA RAG system."""

    def __init__(self, enabled: bool = CRON_ENABLED):
        self.enabled = enabled
        self.tasks: Dict[str, CronTask] = {}
        self._running = False
        self._task_handle: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()

        # Register default maintenance tasks
        self._register_default_tasks()

    def _register_default_tasks(self) -> None:
        def _ci(cfg_key: str, fallback: int) -> int:
            """Read cron interval from dynamic config at registration time (startup)."""
            try:
                from src.core.dynamic_config import get_setting
                return int(get_setting(cfg_key, fallback) or fallback)
            except Exception:
                return fallback

        self.register(
            CronTask(
                name="sync_indexes",
                func=sync_indexes_task,
                interval_sec=_ci("cron_index_sync_interval_sec", CRON_INDEX_SYNC_INTERVAL_SEC),
                description="Reconcile Chroma dense vector index with BM25 sparse index.",
            )
        )
        self.register(
            CronTask(
                name="cleanup_cache",
                func=cleanup_cache_task,
                interval_sec=_ci("cron_cache_cleanup_interval_sec", CRON_CACHE_CLEANUP_INTERVAL_SEC),
                description="Prune stale semantic cache entries and drop old KB versions.",
            )
        )
        self.register(
            CronTask(
                name="check_health",
                func=check_health_task,
                interval_sec=_ci("cron_health_check_interval_sec", CRON_HEALTH_CHECK_INTERVAL_SEC),
                description="Periodic RAG retriever and document collection health heartbeat.",
            )
        )
        self.register(
            CronTask(
                name="sync_tickets",
                func=sync_tickets_task,
                interval_sec=_ci("cron_ticket_sync_interval_sec", CRON_TICKET_SYNC_INTERVAL_SEC),
                description="Audit and synchronize open support tickets.",
            )
        )
        self.register(
            CronTask(
                name="cleanup_logs",
                func=lambda: cleanup_old_logs_task(max_days=14),
                interval_sec=86400,  # once per day — not dynamically configurable
                description="Rotate and clean temporary files and old logs.",
            )
        )
        self.register(
            CronTask(
                name="sync_external_data",
                func=sync_external_knowledge_task,
                interval_sec=_ci("cron_external_sync_interval_sec", CRON_EXTERNAL_SYNC_INTERVAL_SEC),
                description="24-hour sync of certified engineering offices and medical directory from JEA APIs.",
            )
        )

    def register(self, task: CronTask) -> None:
        """Register a new cron task."""
        self.tasks[task.name] = task
        logger.debug("Registered cron task: %s (interval: %ds)", task.name, task.interval_sec)

    def unregister(self, name: str) -> None:
        """Remove a task by name."""
        self.tasks.pop(name, None)

    async def start(self) -> None:
        """Start the background scheduler loop in FastAPI lifespan or asyncio runner."""
        if not self.enabled:
            logger.info("Core cron scheduler is disabled via CRON_ENABLED=False.")
            return
        if self._running:
            logger.warning("Core cron scheduler is already running.")
            return

        self._running = True
        self._stop_event.clear()
        self._task_handle = asyncio.create_task(self._scheduler_loop(), name="jea-core-cron")
        logger.info(
            "Core cron scheduler started with %d registered tasks.",
            len(self.tasks),
        )

    async def stop(self) -> None:
        """Stop the background scheduler loop gracefully."""
        if not self._running:
            return
        logger.info("Stopping core cron scheduler...")
        self._running = False
        self._stop_event.set()
        if self._task_handle and not self._task_handle.done():
            self._task_handle.cancel()
            try:
                await self._task_handle
            except (asyncio.CancelledError, Exception):
                pass
        self._task_handle = None
        logger.info("Core cron scheduler stopped.")

    async def _scheduler_loop(self) -> None:
        """Continuous background loop checking task schedules."""
        # Initial sleep so app startup finishes cleanly without racing
        await asyncio.sleep(5)

        while self._running and not self._stop_event.is_set():
            now = time.time()
            for task in list(self.tasks.values()):
                if not self._running:
                    break
                if task.should_run(now):
                    try:
                        logger.info("[Cron] Triggering scheduled task: %s", task.name)
                        # Offload potentially blocking IO/CPU task to threadpool
                        await asyncio.to_thread(task.execute)
                    except Exception as exc:  # noqa: BLE001
                        logger.error("[Cron] Unhandled exception in task '%s': %s", task.name, exc)

            # Sleep 10 seconds before next evaluation tick
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                break

    def run_task(self, name: str) -> Dict[str, Any]:
        """Synchronously execute a single task by name."""
        if name not in self.tasks:
            raise ValueError(f"Task '{name}' not found. Available: {list(self.tasks.keys())}")
        task = self.tasks[name]
        logger.info("Running cron task manually: %s", name)
        return task.execute()

    def run_all(self) -> Dict[str, Dict[str, Any]]:
        """Synchronously execute all registered tasks sequentially."""
        logger.info("Running all cron tasks sequentially...")
        results = {}
        for name, task in self.tasks.items():
            results[name] = task.execute()
        return results

    def get_status(self) -> Dict[str, Any]:
        """Return diagnostic status of all tasks and the scheduler."""
        task_info = {}
        now = time.time()
        for name, task in self.tasks.items():
            task_info[name] = {
                "description": task.description,
                "interval_sec": task.interval_sec,
                "enabled": task.enabled,
                "last_run": (
                    datetime.fromtimestamp(task.last_run, tz=timezone.utc).isoformat()
                    if task.last_run
                    else None
                ),
                "next_run_in_sec": (
                    max(0, int(task.next_run - now))
                    if task.next_run
                    else 0
                ),
                "last_status": task.last_status,
                "last_error": task.last_error,
                "run_count": task.run_count,
                "last_report": task.last_report,
            }
        return {
            "scheduler_running": self._running,
            "cron_enabled": self.enabled,
            "tasks_count": len(self.tasks),
            "tasks": task_info,
        }


# ─── Singleton Accessor ────────────────────────────────────────────────────────

_scheduler_instance: Optional[CoreCronScheduler] = None


def get_cron_scheduler() -> CoreCronScheduler:
    """Access the global singleton scheduler."""
    global _scheduler_instance
    if _scheduler_instance is None:
        _scheduler_instance = CoreCronScheduler()
    return _scheduler_instance


# ─── CLI Entrypoint ────────────────────────────────────────────────────────────


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    parser = argparse.ArgumentParser(description="JEA RAG Core Cron Job Runner")
    parser.add_argument(
        "--run-once",
        action="store_true",
        help="Run all registered cron tasks once and exit (ideal for Linux crontab)",
    )
    parser.add_argument(
        "--task",
        type=str,
        help="Run a specific task once by name (e.g. sync_indexes, cleanup_cache, check_health)",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run scheduler continuously as a standalone daemon",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print status and schedule of registered tasks",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all registered task names",
    )

    args = parser.parse_args()
    scheduler = get_cron_scheduler()

    if args.list:
        print("Registered Core Cron Tasks:")
        for name, task in scheduler.tasks.items():
            print(f" - {name:16} (every {task.interval_sec:5}s): {task.description}")
        return

    if args.status:
        import json
        print(json.dumps(scheduler.get_status(), indent=2, ensure_ascii=False))
        return

    if args.task:
        result = scheduler.run_task(args.task)
        print(f"Task '{args.task}' result: {result}")
        return

    if args.run_once:
        results = scheduler.run_all()
        for name, res in results.items():
            print(f"[{name}] -> {res}")
        return

    if args.daemon:
        print("Starting Core Cron Scheduler daemon... Press Ctrl+C to terminate.")

        async def _run_daemon():
            await scheduler.start()
            while True:
                await asyncio.sleep(3600)

        try:
            asyncio.run(_run_daemon())
        except (KeyboardInterrupt, SystemExit):
            print("\nShutting down daemon...")
            asyncio.run(scheduler.stop())
        return

    parser.print_help()


if __name__ == "__main__":
    main()

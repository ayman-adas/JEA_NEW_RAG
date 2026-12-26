"""
Jordan Engineers Association - CLI entry point
==============================================

  python main.py                         # web server on port 8000 (same as: python main.py serve)
  python main.py chat                    # chat in the terminal

Knowledge base (official documents = data/texts, expected behaviour = data/flows):
  python main.py ingest-texts            # reset the index and index data/texts
  python main.py ingest-texts --no-reset-db   # incremental (unchanged files are skipped)
  python main.py ingest-pdfs             # convert official PDFs (vision model) -> review -> promote -> index
  python main.py inspect-chunks -f FILE  # show how a document is chunked
"""

import argparse
import socket
import sys
from pathlib import Path

# Force UTF-8 encoding on Windows console
if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, port)) == 0


def kill_port_owner(port: int = 8000):
    """Frees target port if occupied by a stale process on Windows/Linux."""
    if is_port_in_use(port):
        print(f"[INFO] Freeing port {port} from stale listener process...")
        try:
            import subprocess
            import time
            if sys.platform == "win32":
                out = subprocess.check_output(f"netstat -ano | findstr :{port}", shell=True).decode()
                for line in out.strip().splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 5 and "LISTENING" in parts:
                        pid = parts[-1]
                        subprocess.run(f"taskkill /F /PID {pid}", shell=True, capture_output=True)
                time.sleep(0.5)
        except Exception as err:
            print(f"[Warning] Could not auto-free port {port}: {err}")


def run_server(port: int = 8000, workers: int | None = None):
    """Launches the FastAPI Web Server and Arabic/Jordanian AI Chatbot UI on Port 8000."""
    import os
    import sys
    if sys.platform == "win32":
        os.environ.setdefault("PYTHONIOENCODING", "utf-8")
        os.environ.setdefault("PYTHONUTF8", "1")
        try:
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            if hasattr(sys.stderr, "reconfigure"):
                sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    import uvicorn
    target_port = port
    if is_port_in_use(target_port):
        kill_port_owner(target_port)

    env_workers = os.getenv("UVICORN_WORKERS", "").strip()
    effective_workers = workers if workers is not None else (int(env_workers) if env_workers.isdigit() else 4)
    effective_workers = max(1, int(effective_workers))

    print()
    print("=" * 65)
    print("   GUILD KNOWLEDGE BASE RAG WEB SERVER")
    print(f"  - URL: http://0.0.0.0:{target_port}")
    print(f"  - Workers: {effective_workers}")
    print("=" * 65)
    print()

    if effective_workers > 1:
        # Uvicorn requires an import string when spawning multiple worker processes
        uvicorn.run("src.api.main:app", host="0.0.0.0", port=target_port, workers=effective_workers, log_level="info")
    else:
        uvicorn.run("src.api.main:app", host="0.0.0.0", port=target_port, log_level="info")


def resolve_dir(dir_arg, config_default: Path) -> Path:
    if not dir_arg:
        return config_default
    p = Path(dir_arg)
    return p if p.is_absolute() else (BASE_DIR / p).resolve()


def run_ingest_texts(args):
    """Index the official knowledge base (data/texts)."""
    from src.cache_db.document_registry import DocumentRegistry
    from src.config import TEXTS_DIR
    from src.kb_ingestor.batch_ingest import index_texts_directory, reset_storage_db
    from src.kb_ingestor.ingestion import IngestionPipeline

    texts_dir = resolve_dir(getattr(args, "texts_dir", None), TEXTS_DIR)
    reset = not args.no_reset_db and not args.dry_run
    print(f"Indexing {texts_dir} (reset: {reset}, dry run: {args.dry_run})")
    if reset:
        reset_storage_db()
    count = index_texts_directory(texts_dir, IngestionPipeline(), DocumentRegistry(), dry_run=args.dry_run)
    print(f"Done: {count} files indexed.")


def run_ingest_pdfs(args):
    """Convert the official PDFs, promote the files without open review issues, index them."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("convert_pdfs", BASE_DIR / "tools" / "convert_pdfs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    convert_main = module.main

    convert_args = ["--dry-run"] if args.dry_run else []
    if getattr(args, "pdfs_dir", None):
        convert_args += ["--pdf-dir", str(resolve_dir(args.pdfs_dir, BASE_DIR))]
    code = convert_main(convert_args)
    if args.dry_run or code == 2:
        return
    convert_main(["--promote"])
    args.no_reset_db = True
    run_ingest_texts(args)


def run_terminal_chat(args=None):
    """Chat with the assistant in the terminal (keeps the conversation history)."""
    from src.assistant.engine import get_engine

    engine = get_engine()
    history = []
    print("Type your question (exit / q to quit).")
    while True:
        try:
            user_input = input("\n> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q", "خروج"):
            break
        try:
            res = engine.respond(user_input, history=history, session_id="terminal")
        except Exception as exc:  # noqa: BLE001
            print(f"Error: {exc}")
            continue
        print("\n" + res["answer"])
        for s in res.get("sources", []):
            print(f"  [{s.get('n')}] {s.get('title')} {('p.' + str(s['page'])) if s.get('page') else ''}")
        u = res.get("understanding") or {}
        print(f"  ({u.get('intent')} -> {res.get('action')}, {res.get('timings', {}).get('total')} ms)")
        history += [{"role": "user", "content": user_input}, {"role": "assistant", "content": res["answer"]}]


def run_inspect_chunks(args):
    """Runs Parent-Child Chunking Inspector and saves report to data/chunking_logs/."""
    from src.kb_ingestor.inspect_chunking import inspect_file_chunking, interactive_menu
    file_arg = getattr(args, "file", None)
    if file_arg:
        inspect_file_chunking(Path(file_arg))
    else:
        interactive_menu()



def main():
    parser = argparse.ArgumentParser(description="Jordan Engineers Association assistant CLI",
                                     formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("chat", help="chat in the terminal")
    serve = sub.add_parser("serve", help="web server (default)")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--workers", type=int, default=None, help="number of Uvicorn worker processes (default: UVICORN_WORKERS or 4)")

    for name, aliases, help_text in (
        ("ingest-texts", ["ingest-kb", "ingest-all", "ingest", "ingest-markdown", "ingest-markdowns"],
         "index the official knowledge base (data/texts)"),
        ("ingest-pdfs", [], "convert official PDFs with the vision model, promote, index"),
    ):
        p = sub.add_parser(name, aliases=aliases, help=help_text)
        p.add_argument("--texts-dir", type=str)
        p.add_argument("--pdfs-dir", type=str)
        p.add_argument("--no-reset-db", action="store_true", help="incremental: keep the index")
        p.add_argument("--dry-run", action="store_true")

    inspect_parser = sub.add_parser("inspect-chunks", aliases=["inspect-chunking"], help="show document chunking")
    inspect_parser.add_argument("--file", "-f", type=str)

    cron_parser = sub.add_parser("cron", help="periodic maintenance tasks")
    cron_parser.add_argument("--run-once", action="store_true")
    cron_parser.add_argument("--task", type=str)
    cron_parser.add_argument("--daemon", action="store_true")
    cron_parser.add_argument("--status", action="store_true")
    cron_parser.add_argument("--list", action="store_true")

    if len(sys.argv) == 1:
        run_server(port=8000)
        return
    args = parser.parse_args()

    if args.command == "chat":
        run_terminal_chat(args)
    elif args.command == "serve":
        run_server(port=args.port, workers=args.workers)
    elif args.command in ("ingest-texts", "ingest-kb", "ingest-all", "ingest", "ingest-markdown", "ingest-markdowns"):
        run_ingest_texts(args)
    elif args.command == "ingest-pdfs":
        run_ingest_pdfs(args)
    elif args.command in ("inspect-chunks", "inspect-chunking"):
        run_inspect_chunks(args)
    elif args.command == "cron":
        from src.core.cronjob import get_cron_scheduler
        scheduler = get_cron_scheduler()
        if args.list:
            print("Registered Core Cron Tasks:")
            for name, task in scheduler.tasks.items():
                print(f" - {name:16} (every {task.interval_sec:5}s): {task.description}")
        elif args.status:
            import json
            print(json.dumps(scheduler.get_status(), indent=2, ensure_ascii=False))
        elif args.task:
            res = scheduler.run_task(args.task)
            print(f"Task '{args.task}' result: {res}")
        elif args.daemon:
            import asyncio
            print("Starting Core Cron Scheduler daemon... Press Ctrl+C to stop.")
            async def _run():
                await scheduler.start()
                while True:
                    await asyncio.sleep(3600)
            try:
                asyncio.run(_run())
            except (KeyboardInterrupt, SystemExit):
                print("\nStopping daemon...")
                asyncio.run(scheduler.stop())
        else:
            results = scheduler.run_all()
            for name, res in results.items():
                print(f"[{name}] -> {res}")
    else:
        run_server(port=8000)


if __name__ == "__main__":
    main()

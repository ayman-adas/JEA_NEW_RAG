import hashlib
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.config import CRAWL_CACHE_DIR, REGISTRY_DB_PATH


class DocumentRegistry:
    """SQLite-backed registry of processed documents.

    Connections are opened per operation via a context manager that *closes* the
    connection on exit (``with sqlite3.connect(...)`` only manages the
    transaction, it leaks the handle). This prevents file-handle exhaustion
    under continuous ingestion.
    """

    def __init__(self, db_path: Path = REGISTRY_DB_PATH):
        self.db_path = Path(db_path).resolve()
        self._init_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        from src.cache_db.sqlite_utils import ensure_sqlite_schema

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            ensure_sqlite_schema(conn, "processed_documents", self._create_tables)
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _create_tables(conn: sqlite3.Connection) -> None:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS processed_documents (
                source_id TEXT PRIMARY KEY,
                file_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                source_type TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                total_pages INTEGER DEFAULT 1,
                parsed_md_path TEXT DEFAULT '',
                status TEXT DEFAULT 'active',
                last_processed TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        try:
            cursor.execute("ALTER TABLE processed_documents ADD COLUMN parsed_md_path TEXT DEFAULT '';")
        except sqlite3.OperationalError:
            pass  # column already exists
        conn.commit()

    def _init_db(self):
        with self._connection() as conn:
            self._create_tables(conn)

    def register_document(self, doc_dict: Dict[str, Any], file_path: Path, status: str = "active"):
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO processed_documents
                (source_id, file_name, file_path, source_type, content_hash, total_pages, parsed_md_path, status, last_processed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP);
            """, (
                doc_dict["source_id"],
                doc_dict["file_name"],
                str(file_path.resolve()),
                doc_dict["source_type"],
                doc_dict.get("content_hash", ""),
                doc_dict.get("total_pages", 1),
                doc_dict.get("parsed_md_path", ""),
                status,
            ))
            conn.commit()

    def get_document(self, source_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM processed_documents WHERE source_id = ?;", (source_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_by_content_hash(self, content_hash: str) -> Optional[Dict[str, Any]]:
        """Return an existing document with the same content hash, if any.

        Enables cheap deduplication: an unchanged file can be skipped entirely.
        """
        if not content_hash:
            return None
        with self._connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM processed_documents WHERE content_hash = ? LIMIT 1;",
                (content_hash,),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def list_documents(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM processed_documents ORDER BY last_processed DESC;")
            return [dict(r) for r in cursor.fetchall()]

    def update_status(self, source_id: str, status: str):
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE processed_documents SET status = ? WHERE source_id = ?;", (status, source_id))
            conn.commit()

    def delete_document(self, source_id: str):
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM processed_documents WHERE source_id = ?;", (source_id,))
            conn.commit()


class AdminManager:
    def __init__(self):
        from src.kb_ingestor.ingestion import IngestionPipeline
        self.registry = DocumentRegistry()
        self.pipeline = IngestionPipeline()

    def process_and_index_document(self, file_path: Path, status: str = "active") -> Dict[str, Any]:
        file_path = Path(file_path).resolve()
        res = self.pipeline.process_file(file_path)
        doc = res["document"]
        self.registry.register_document(doc, file_path, status=status)
        return res

    def exclude_document(self, source_id: str):
        self.pipeline.indexer.delete_document_chunks(source_id)
        self.pipeline.catalog.remove(source_id)
        self.registry.update_status(source_id, "excluded")

    def list_documents(self) -> List[Dict[str, Any]]:
        return self.registry.list_documents()


class WebsiteCrawlerCache:
    """Persists crawled web pages to disk keyed by URL hash.

    Previously write-only (saved but never read back), which meant the crawler
    cache could never be reused. This adds the missing read/list/clear API so the
    cache is actually a cache.
    """

    def __init__(self, cache_dir: Path = CRAWL_CACHE_DIR):
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, url: str) -> Path:
        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"crawl_{url_hash}.txt"

    def save_crawled_page(self, url: str, content: str) -> Path:
        file_path = self._path_for(url)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(f"# Source URL: {url}\n\n{content}")
        return file_path

    def get_crawled_page(self, url: str) -> Optional[str]:
        file_path = self._path_for(url)
        if not file_path.exists():
            return None
        with open(file_path, "r", encoding="utf-8") as f:
            raw = f.read()
        # Strip the header line we wrote on save.
        parts = raw.split("\n\n", 1)
        return parts[1] if len(parts) == 2 else raw

    def has_crawled_page(self, url: str) -> bool:
        return self._path_for(url).exists()

    def list_crawled_pages(self) -> List[Path]:
        return sorted(self.cache_dir.glob("crawl_*.txt"))

    def clear(self):
        for path in self.list_crawled_pages():
            try:
                path.unlink()
            except OSError:
                pass

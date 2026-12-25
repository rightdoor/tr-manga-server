"""SQLite WAL persistence for the file store, with legacy table cleanup and TTL-based pruning."""
import os
import shutil
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

from .domain import now_iso


def _parse_ts(value):
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


class Store:
    def __init__(self, base):
        os.makedirs(base, exist_ok=True)
        self.base = base
        self.path = os.path.join(base, "manga.db")
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._migrate()

    def _migrate(self):
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA temp_store=MEMORY")
        stmts = [
            """CREATE TABLE IF NOT EXISTS files (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                path TEXT NOT NULL,
                size INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                width INTEGER NOT NULL DEFAULT 0,
                height INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )""",
            "DROP TABLE IF EXISTS sessions",
            "DROP TABLE IF EXISTS artifacts",
            "DROP TABLE IF EXISTS events",
            "DROP INDEX IF EXISTS idx_events_session",
            "CREATE INDEX IF NOT EXISTS idx_files_created_at ON files(created_at)",
        ]
        with self._lock:
            for stmt in stmts:
                self._conn.execute(stmt)
            self._conn.commit()

    def cleanup_legacy(self, files_dir):
        removed = 0
        with self._lock:
            try:
                rows = self._conn.execute("SELECT id, path FROM files").fetchall()
                legacy_root = os.path.abspath(os.path.join(files_dir, "sessions"))
                for row in rows:
                    path = os.path.abspath(row["path"] or "")
                    if path == legacy_root or path.startswith(legacy_root + os.sep):
                        self._conn.execute("DELETE FROM files WHERE id=?", (row["id"],))
                        removed += 1
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        sessions_dir = os.path.join(files_dir, "sessions")
        if os.path.isdir(sessions_dir):
            shutil.rmtree(sessions_dir, ignore_errors=True)
        return removed

    def close(self):
        with self._lock:
            self._conn.close()

    def _insert_file(self, f):
        if not f.get("created_at"):
            f["created_at"] = now_iso()
        self._conn.execute(
            """INSERT INTO files(id, filename, path, size, sha256, width, height, created_at)
               VALUES(?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET filename=excluded.filename, path=excluded.path, size=excluded.size,
               sha256=excluded.sha256, width=excluded.width, height=excluded.height, created_at=excluded.created_at""",
            (f["file_id"], f["filename"], f["path"], f["size"], f["sha256"], f.get("width", 0), f.get("height", 0), f["created_at"]),
        )

    def save_file(self, f):
        with self._lock:
            try:
                self._insert_file(f)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def save_files(self, records):
        if not records:
            return
        with self._lock:
            try:
                for record in records:
                    self._insert_file(record)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def _row_file(self, row):
        out = {
            "file_id": row["id"],
            "filename": row["filename"],
            "path": row["path"],
            "size": row["size"],
            "sha256": row["sha256"],
            "created_at": row["created_at"],
        }
        if row["width"]:
            out["width"] = row["width"]
        if row["height"]:
            out["height"] = row["height"]
        return out

    def get_file(self, file_id):
        with self._lock:
            row = self._conn.execute("SELECT * FROM files WHERE id=?", (file_id,)).fetchone()
        return self._row_file(row) if row else None

    def list_files(self):
        with self._lock:
            rows = self._conn.execute("SELECT * FROM files").fetchall()
        return [self._row_file(r) for r in rows]

    def delete_file(self, file_id):
        with self._lock:
            try:
                self._conn.execute("DELETE FROM files WHERE id=?", (file_id,))
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def expired_files(self, ttl_seconds, now=None):
        if not ttl_seconds or ttl_seconds <= 0:
            return []
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        cutoff = (current - timedelta(seconds=float(ttl_seconds))).astimezone(timezone.utc)
        cutoff_text = cutoff.isoformat(timespec="microseconds").replace("+00:00", "Z")
        with self._lock:
            rows = self._conn.execute("SELECT * FROM files WHERE created_at <= ?", (cutoff_text,)).fetchall()
        out = []
        for row in rows:
            rec = self._row_file(row)
            created = _parse_ts(rec.get("created_at"))
            if created is None:
                continue
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            if (current - created).total_seconds() >= ttl_seconds:
                out.append(rec)
        return out

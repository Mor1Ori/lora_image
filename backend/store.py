"""SQLite is both the durable FIFO queue and the experiment history."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import sqlite3
from uuid import uuid4

from .models import Generation, Job, Result, Status


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def decode(row: sqlite3.Row) -> Job:
    values = dict(row)
    values.pop("seq")
    values["params"] = Generation.model_validate_json(values["params"])
    if values["result"]:
        values["result"] = Result.model_validate_json(values["result"])
    return Job(**values)


class Store:
    def __init__(self, root: Path):
        self.root = root
        self.db = root / "jobs.sqlite3"

    @contextmanager
    def connection(self):
        # One short-lived connection per operation, safe across threads/processes.
        db = sqlite3.connect(self.db, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def initialize(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS jobs (
                    seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE,
                    parent_id TEXT, params TEXT NOT NULL, created_at TEXT NOT NULL,
                    started_at TEXT, finished_at TEXT,
                    status TEXT NOT NULL DEFAULT 'queued',
                    stage TEXT, progress INTEGER NOT NULL DEFAULT 0,
                    error TEXT, result TEXT
                );
                CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(status, seq);
                CREATE TABLE IF NOT EXISTS reviews (
                    token TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id),
                    ordering TEXT NOT NULL, created_at TEXT NOT NULL,
                    submitted_at TEXT, response TEXT
                );
                CREATE INDEX IF NOT EXISTS reviews_job ON reviews(job_id, submitted_at);
            """)

    def enqueue(self, params: Generation, parent_id: str | None = None) -> Job:
        job_id = uuid4().hex
        with self.connection() as db:
            db.execute("INSERT INTO jobs (id, parent_id, params, created_at) VALUES (?,?,?,?)",
                       (job_id, parent_id, params.model_dump_json(), now()))
            return decode(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def get(self, job_id: str) -> Job | None:
        with self.connection() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            return decode(row) if row else None

    def history(self, status: Status | None, limit: int, offset: int, q: str = "", batch: str = "",
                seed: int | None = None, base_model: str | None = None) -> list[Job]:
        return self.history_page(status, limit, offset, q, batch, seed, base_model, count=False)[0]

    def history_page(self, status: Status | None, limit: int, offset: int, q: str = "", batch: str = "",
                     seed: int | None = None, base_model: str | None = None, *,
                     count: bool = True) -> tuple[list[Job], int | None]:
        where = """FROM jobs WHERE (? IS NULL OR status=?)
                   AND (?='' OR json_extract(params,'$.batch')=?)
                   AND (? IS NULL OR json_extract(params,'$.seed')=?)
                   AND (? IS NULL OR coalesce(json_extract(params,'$.base_model'),'sd15')=?)
                   AND (?='' OR instr(lower(json_extract(params,'$.prompt')), lower(?))>0
                        OR instr(id,lower(?))>0)"""
        args = (status, status, batch, batch, seed, seed, base_model, base_model, q, q, q)
        with self.connection() as db:
            total = None
            if count:
                # Read the count and the page from the same queue snapshot.
                db.execute("BEGIN")
                total = db.execute("SELECT count(*) " + where, args).fetchone()[0]
            rows = db.execute("SELECT * " + where + " ORDER BY seq DESC LIMIT ? OFFSET ?",
                              (*args, limit, offset))
            return [decode(row) for row in rows], total

    def delete_job(self, job_id: str) -> bool:
        """Remove one finished job. Return False if file cleanup is still pending."""
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise KeyError(job_id)
        folder = self.root.resolve() / "jobs" / job_id
        staged = None
        try:
            with self.connection() as db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()
                if row is None:
                    raise KeyError(job_id)
                if row["status"] in ("queued", "running"):
                    raise ValueError("排队中或生成中的记录暂不能删除")
                if folder.resolve() != folder or folder.is_symlink():
                    raise OSError("Unexpected job directory")
                if folder.exists():
                    if not folder.is_dir():
                        raise OSError("Invalid job directory")
                    # Keep the original recoverable until the transaction commits.
                    staged = folder.rename(folder.with_name(".deleted-" + uuid4().hex))
                db.execute("DELETE FROM reviews WHERE job_id=?", (job_id,))
                db.execute("DELETE FROM jobs WHERE id=?", (job_id,))
        except Exception:
            if staged is not None:
                staged.rename(folder)
            raise
        if staged is not None:
            try:
                shutil.rmtree(staged)
            except OSError:
                return False
        return True

    def batches(self) -> list[str]:
        with self.connection() as db:
            rows = db.execute("""SELECT DISTINCT json_extract(params,'$.batch') AS batch
                               FROM jobs WHERE batch IS NOT NULL AND batch<>'' ORDER BY batch""")
            return [row["batch"] for row in rows]

    def recover(self) -> int:
        # Only the worker holding the exclusive lock may recover an old run.
        with self.connection() as db:
            return db.execute("""UPDATE jobs SET status='interrupted', finished_at=?,
                                error='Worker stopped before completion. Retry to create a new job.'
                                WHERE status='running'""", (now(),)).rowcount

    def claim(self) -> Job | None:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY seq LIMIT 1").fetchone()
            if row is None:
                return None
            db.execute("UPDATE jobs SET status='running', stage='loading', started_at=? WHERE id=?",
                       (now(), row["id"]))
            return decode(db.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone())

    def update_progress(self, job_id: str, stage: str, percent: int):
        with self.connection() as db:
            db.execute("UPDATE jobs SET stage=?, progress=? WHERE id=? AND status='running'",
                       (stage, percent, job_id))

    def finish(self, job_id: str, result: Result):
        with self.connection() as db:
            db.execute("""UPDATE jobs SET status='succeeded', stage='done', progress=100,
                       result=?, finished_at=? WHERE id=? AND status='running'""",
                       (result.model_dump_json(), now(), job_id))

    def fail(self, job_id: str, error: str):
        with self.connection() as db:
            db.execute("""UPDATE jobs SET status='failed', finished_at=?, error=?
                       WHERE id=? AND status='running'""", (now(), error, job_id))

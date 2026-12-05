"""SQLite storage for arXiv papers.

One table, `papers`, keyed by the arXiv identifier without its version suffix
(e.g. "2412.01234"), so the same paper is never stored twice.
"""

import sqlite3
from pathlib import Path

# The database lives in data/, which is git-ignored: it is rebuilt by ingest.py.
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "papers.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id          TEXT PRIMARY KEY,   -- arXiv id without version, e.g. 2412.01234
    title       TEXT NOT NULL,
    abstract    TEXT NOT NULL,
    authors     TEXT NOT NULL,      -- names joined with ", "
    categories  TEXT NOT NULL,      -- arXiv categories joined with " "
    published   TEXT NOT NULL,      -- ISO 8601 date of the first version
    url         TEXT NOT NULL       -- link to the abstract page
);
"""


def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open the database (creating the folder and the table if needed)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row  # rows behave like dicts: row["title"]
    conn.executescript(SCHEMA)
    return conn


def insert_papers(conn: sqlite3.Connection, papers: list[dict]) -> int:
    """Insert papers, skipping ids already present. Returns how many were new."""
    before = conn.total_changes
    conn.executemany(
        """
        INSERT OR IGNORE INTO papers (id, title, abstract, authors, categories, published, url)
        VALUES (:id, :title, :abstract, :authors, :categories, :published, :url)
        """,
        papers,
    )
    conn.commit()
    return conn.total_changes - before


def count_papers(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]

"""Compute and cache Mistral embeddings for the papers stored in SQLite.

Usage (from the project root, with the virtual environment active):
    python -m src.embed

Only papers that are not cached yet are sent to the API, so re-running is cheap.
The cache is two aligned files in data/:
    embeddings.npy   float32 matrix, one row per paper, each row of norm 1
    embedding_ids.json   the arXiv id of each row, in the same order
"""

import json
import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from mistralai.client import Mistral
from mistralai.client.errors import MistralError

from src.db import connect

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VECTORS_PATH = DATA_DIR / "embeddings.npy"
IDS_PATH = DATA_DIR / "embedding_ids.json"

MODEL = "mistral-embed"
BATCH_SIZE = 32  # abstracts per request: about 8k tokens, well under the request limit


def get_client() -> Mistral:
    load_dotenv()  # reads MISTRAL_API_KEY from .env
    return Mistral(api_key=os.environ["MISTRAL_API_KEY"])


def paper_text(title: str, abstract: str) -> str:
    """The text that represents a paper: its title, then its abstract."""
    return f"{title}\n\n{abstract}"


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to norm 1, so that a dot product between rows is their cosine."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms


def embed_texts(client: Mistral, texts: list[str], max_retries: int = 5) -> np.ndarray:
    """Embed texts in batches. Waits and retries when the API rate limit (HTTP 429) is hit."""
    rows = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        for attempt in range(max_retries):
            try:
                response = client.embeddings.create(model=MODEL, inputs=batch)
                break
            except MistralError as error:
                if error.status_code != 429 or attempt == max_retries - 1:
                    raise
                wait = 2**attempt  # 1, 2, 4, 8 seconds
                print(f"Rate limited, waiting {wait}s...")
                time.sleep(wait)
        rows.extend(item.embedding for item in response.data)
        print(f"Embedded {min(start + BATCH_SIZE, len(texts))}/{len(texts)}")
    return normalize(np.array(rows, dtype=np.float32))


def load_cache() -> tuple[np.ndarray, list[str]]:
    """Return the cached vectors and their ids, or an empty cache."""
    if VECTORS_PATH.exists() and IDS_PATH.exists():
        return np.load(VECTORS_PATH), json.loads(IDS_PATH.read_text())
    return np.empty((0, 0), dtype=np.float32), []


def save_cache(vectors: np.ndarray, ids: list[str]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(VECTORS_PATH, vectors)
    IDS_PATH.write_text(json.dumps(ids))


def main() -> None:
    vectors, ids = load_cache()
    known = set(ids)

    conn = connect()
    rows = conn.execute("SELECT id, title, abstract FROM papers").fetchall()
    conn.close()
    missing = [row for row in rows if row["id"] not in known]

    if not missing:
        print(f"All {len(ids)} papers are already embedded.")
        return

    print(f"{len(ids)} papers cached, {len(missing)} to embed.")
    new_vectors = embed_texts(get_client(), [paper_text(r["title"], r["abstract"]) for r in missing])

    vectors = new_vectors if len(ids) == 0 else np.vstack([vectors, new_vectors])
    ids = ids + [r["id"] for r in missing]
    save_cache(vectors, ids)
    print(f"Done. Cache holds {len(ids)} papers, vectors of dimension {vectors.shape[1]}.")


if __name__ == "__main__":
    main()

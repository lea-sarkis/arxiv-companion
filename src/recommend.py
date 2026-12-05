"""Recommend recent arXiv papers from a few papers the user liked.

Multi-centre profile: each liked paper ("seed") is kept as its own vector, and a
candidate paper's score is its highest cosine similarity to any seed. The seed
that achieves this maximum is shown to the user as the reason for the suggestion.

Usage (from the project root, with the virtual environment active):
    python -m src.recommend 1706.03762 2005.14165
"""

import sys

import arxiv
import numpy as np

from src.db import connect
from src.embed import embed_texts, get_client, load_cache, paper_text
from src.ingest import clean, strip_version


# ---------------------------------------------------------------------------
# Plumbing (given): fetch and embed the user's favourite papers
# ---------------------------------------------------------------------------

def fetch_seed_papers(arxiv_ids: list[str]) -> list[dict]:
    """Fetch id, title and abstract of the given arXiv papers."""
    search = arxiv.Search(id_list=arxiv_ids, max_results=len(arxiv_ids))
    client = arxiv.Client(delay_seconds=3.0, num_retries=3)
    return [
        {
            "id": strip_version(result.get_short_id()),
            "title": clean(result.title),
            "abstract": clean(result.summary),
        }
        for result in client.results(search)
    ]


def embed_seeds(seeds: list[dict]) -> np.ndarray:
    """Embed the seed papers exactly like the candidates (same text, same model, norm 1)."""
    return embed_texts(get_client(), [paper_text(s["title"], s["abstract"]) for s in seeds])


def score_multi_center(paper_vectors: np.ndarray, seed_vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Score every candidate paper against the seeds."""
    N = paper_vectors.shape[0]   # number of candidate papers
    n = seed_vectors.shape[0]    # number of seed papers
    scores = np.zeros(N)
    nearest = np.zeros(N, dtype=int)
    """
    for j in range(N):
        similarities = [np.dot(paper_vectors[j], seed_vectors[i]) for i in range(n)]
        scores[j] = max(similarities)
        nearest[j] = np.argmax(similarities)
    return scores, nearest
    IL Y A UNE MANIERE + RAPIDE QUE LA BOUCLE """
    similarities = paper_vectors @ seed_vectors.T   # (N, n) matrix of all cosines
    return similarities.max(axis=1), similarities.argmax(axis=1)


def top_k(scores: np.ndarray, k: int, exclude: set[int]) -> np.ndarray:
    """Return the indices of the k highest scores, best first, skipping indices in `exclude`."""
    masked = scores.astype(float).copy()
    for i in exclude:
        masked[i] = -np.inf
    order = np.argsort(-masked)
    allowed = len(scores) - len(exclude)
    return order[:min(k, allowed)]


def recommend(seed_ids: list[str], k: int = 10) -> list[dict]:
    """Return the k best candidates for these seeds, each with the seed it is closest to."""
    paper_vectors, paper_ids = load_cache()
    if len(paper_ids) == 0:
        raise RuntimeError("No embeddings yet: run `python -m src.ingest` then `python -m src.embed`.")

    seeds = fetch_seed_papers(seed_ids)
    if not seeds:
        raise ValueError("None of these arXiv ids was found.")
    seed_vectors = embed_seeds(seeds)

    scores, nearest = score_multi_center(paper_vectors, seed_vectors)
    seed_id_set = {s["id"] for s in seeds}
    exclude = {j for j, pid in enumerate(paper_ids) if pid in seed_id_set}
    best = top_k(scores, k, exclude)

    conn = connect()
    results = []
    for j in best:
        row = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_ids[j],)).fetchone()
        results.append(
            {
                **dict(row),
                "score": float(scores[j]),
                "closest_seed": seeds[int(nearest[j])]["title"],
            }
        )
    conn.close()
    return results


def main() -> None:
    seed_ids = sys.argv[1:]
    if not seed_ids:
        print("Give at least one arXiv id, e.g. python -m src.recommend 1706.03762")
        return
    for rank, paper in enumerate(recommend(seed_ids), start=1):
        print(f"{rank:2d}. [{paper['score']:.3f}] {paper['title']}")
        print(f"    close to: {paper['closest_seed']}")
        print(f"    {paper['url']}")


if __name__ == "__main__":
    main()

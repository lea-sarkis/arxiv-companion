"""Fetch the latest arXiv papers in chosen categories and store them in SQLite.

Usage (from the project root, with the virtual environment active):
    python -m src.ingest
    python -m src.ingest --categories cs.LG cs.CL q-bio.NC --max 500
"""

import argparse

import arxiv

from src.db import connect, count_papers, insert_papers

DEFAULT_CATEGORIES = ["cs.LG", "cs.CL"]


def clean(text: str) -> str:
    """Collapse the line breaks and repeated spaces arXiv leaves in titles and abstracts."""
    return " ".join(text.split())


def strip_version(short_id: str) -> str:
    """'2412.01234v2' -> '2412.01234'. rsplit keeps old ids like 'solv-int/9901001v1' intact."""
    return short_id.rsplit("v", 1)[0]


def to_record(result: arxiv.Result) -> dict:
    """Turn one arXiv API result into a row for the papers table."""
    paper_id = strip_version(result.get_short_id())
    return {
        "id": paper_id,
        "title": clean(result.title),
        "abstract": clean(result.summary),
        "authors": ", ".join(author.name for author in result.authors),
        "categories": " ".join(result.categories),
        "published": result.published.date().isoformat(),
        "url": f"https://arxiv.org/abs/{paper_id}",
    }


def fetch_latest(categories: list[str], max_results: int) -> list[dict]:
    """Return the most recent papers whose categories include any of `categories`."""
    query = " OR ".join(f"cat:{c}" for c in categories)  # e.g. "cat:cs.LG OR cat:cs.CL"
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,  # newest first
        sort_order=arxiv.SortOrder.Descending,
    )
    # arXiv asks for at most one request every 3 seconds: the client waits between pages.
    client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=3)
    return [to_record(result) for result in client.results(search)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest recent arXiv papers into SQLite.")
    parser.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    parser.add_argument("--max", type=int, default=500, help="number of papers to fetch")
    args = parser.parse_args()

    print(f"Fetching up to {args.max} papers in {', '.join(args.categories)}...")
    papers = fetch_latest(args.categories, args.max)

    conn = connect()
    new = insert_papers(conn, papers)
    print(f"Fetched {len(papers)} papers, {new} new. Database now holds {count_papers(conn)}.")
    conn.close()


if __name__ == "__main__":
    main()

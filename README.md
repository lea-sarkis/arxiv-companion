# arxiv-companion

When I started reading research papers, the hardest part wasn't reading them, it was knowing **which ones to read**. arXiv publishes hundreds of new papers every day in machine learning alone, and most tools are built for researchers who already know their field.

This project is my attempt at a tool for students getting started in research: you give it a few papers you liked, and it suggests recent arXiv papers that are close to them, telling you *why* each one was suggested.

> **Status: v0.** The recommendation pipeline works end to end and is tested. The offline evaluation, the reading assistant and deployment are not done yet (see the roadmap below).

![screenshot](screenshot.png)

## How it works

1. **Ingestion** (`src/ingest.py`): fetches the latest papers from the arXiv API for the categories you choose (`cs.LG`, `cs.CL`, `quant-ph`...) and stores them in a local SQLite database. Papers are keyed by their arXiv id, so running it again never creates duplicates.
2. **Embeddings** (`src/embed.py`): turns each paper (title + abstract) into a 1024-dimensional vector with `mistral-embed`, normalized to norm 1. Vectors are cached on disk, so only new papers are sent to the API.
3. **Recommendation** (`src/recommend.py`): your favourite papers are embedded the same way. Each liked paper is kept as its own "centre", and a candidate paper gets the score of its closest centre:

   ```
   S = V @ P.T                 # cosine similarity between every candidate and every liked paper
   score[j]   = max_i S[j, i]  # how close paper j is to your interests
   nearest[j] = argmax_i S[j, i]  # which liked paper it is closest to -> shown as "Close to"
   ```

   I use one centre per liked paper instead of averaging them, because if you like two very different topics, the average lands between them and matches neither.
4. **Interface** (`app.py`): a small Streamlit app to update the database and get recommendations.

## Setup

You need Python 3.10+ and a Mistral API key. Note that the Mistral API is **not free**: you need prepaid credits or a plan that includes API usage. Embedding 500 abstracts costs a few cents.

```bash
git clone https://github.com/<your-username>/arxiv-companion.git
cd arxiv-companion
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (PowerShell)
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

Then copy `.env.example` to `.env` and put your key in it:

```
MISTRAL_API_KEY=your_key_here
```

## Usage

```bash
# 1. fetch recent papers (default: cs.LG and cs.CL, 500 papers)
python -m src.ingest --categories cs.LG cs.CL quant-ph --max 500

# 2. compute embeddings for the new papers
python -m src.embed

# 3. get recommendations from arXiv ids of papers you liked
python -m src.recommend 1706.03762 2005.14165

# or use the interface
streamlit run app.py
```

Tests:

```bash
python -m pytest -v
```

## Project structure

```
src/
  db.py          SQLite storage
  ingest.py      arXiv API -> SQLite
  embed.py       Mistral embeddings + on-disk cache
  recommend.py   multi-centre recommendation
app.py           Streamlit interface
tests/           pytest tests for the scoring functions
```

## Known limitations

- **Ingestion takes the N most recent papers**, not "everything since last time". If you don't run it for a few days, you miss papers. Also, big categories like `cs.LG` fill most of the sample, so smaller ones like `quant-ph` are underrepresented.
- **No evaluation yet.** The recommendations look reasonable when I try them, but I haven't measured anything, so I can't claim they are good.
- **Embeddings only.** Pure semantic similarity can miss very specific technical terms that a keyword search would catch.
- Everything runs locally; there is no deployed version yet.

## Roadmap

- [ ] **Offline evaluation**: build profiles from real researchers' earlier papers and check whether their later papers rank in the top 10 (Recall@10, nDCG@10), compared with TF-IDF and BM25 baselines and an open-source embedding model.
- [ ] Ingest by date range instead of a fixed number of papers.
- [ ] Hybrid scoring (embeddings + BM25) and diversity in the top 10 (MMR).
- [ ] Learn from feedback ("interested" / "not interested").
- [ ] **Reading assistant**: a beginner summary of a paper (main idea, prerequisites, glossary) and a chat that answers questions with citations to the paper's sections.
- [ ] **Reproduction guide**: an agent that finds the paper's code and data and proposes a small experiment to reproduce one result.
- [ ] Deploy on Hugging Face (Space for the demo, dataset for storage, daily update with GitHub Actions).

## License

MIT

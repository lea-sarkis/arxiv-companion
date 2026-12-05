"""Streamlit interface: daily arXiv recommendations from a few papers you liked.

Run from the project root, with the virtual environment active:
    streamlit run app.py
"""

import streamlit as st

from src import embed
from src.db import connect, count_papers, insert_papers
from src.ingest import DEFAULT_CATEGORIES, fetch_latest
from src.recommend import recommend

st.set_page_config(page_title="arXiv companion", layout="centered")
st.title("arXiv companion")
st.caption("Daily arXiv recommendations for students getting started in research.")

# --- Sidebar: keep the local paper database up to date ---------------------------
with st.sidebar:
    st.header("Paper database")
    count_box = st.empty()

    categories = st.multiselect(
        "Categories",
        options=["cs.LG", "cs.CL", "cs.AI", "cs.CV", "stat.ML", "q-bio.NC", "quant-ph"],
        default=DEFAULT_CATEGORIES,
    )
    if st.button("Fetch latest papers", disabled=not categories):
        with st.spinner("Fetching from arXiv (about 20 s)..."):
            conn = connect()
            new = insert_papers(conn, fetch_latest(categories, 500))
            conn.close()
        with st.spinner("Computing embeddings for new papers..."):
            embed.main()  # only embeds papers that are not cached yet
        st.success(f"{new} new papers added.")
    conn = connect()
    count_box.write(f"{count_papers(conn)} papers stored.")
    conn.close()

# --- Main area: recommendations ---------------------------------------------------
st.subheader("Papers you liked")
raw_ids = st.text_input(
    "arXiv ids, separated by spaces",
    placeholder="e.g. 1706.03762 2005.14165",
)
k = st.slider("Number of recommendations", min_value=5, max_value=20, value=10)

if st.button("Recommend", type="primary", disabled=not raw_ids.strip()):
    seed_ids = raw_ids.split()
    try:
        with st.spinner("Finding papers close to yours..."):
            results = recommend(seed_ids, k=k)
    except (RuntimeError, ValueError) as error:  # empty cache, or unknown ids
        st.error(str(error))
    else:
        for rank, paper in enumerate(results, start=1):
            st.markdown(f"**{rank}. [{paper['title']}]({paper['url']})**")
            st.caption(
                f"Close to: *{paper['closest_seed']}* · similarity {paper['score']:.3f} · "
                f"{paper['published']} · {paper['categories']}"
            )
            with st.expander("Abstract"):
                st.write(paper["abstract"])

"""Streamlit demo: chat, retrieved chunks, citations, latency breakdown.

    uv run streamlit run ui/app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag import pipeline, store  # noqa: E402
from rag.config import settings  # noqa: E402

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading embedding + reranker models…")
def warm():
    pipeline.warm()
    return True


def sidebar(vectors: int) -> None:
    with st.sidebar:
        st.header("Index")
        st.metric("Chunks indexed", f"{vectors:,}")
        st.caption(f"Collection `{settings.qdrant_collection}`")

        st.header("Settings")
        st.write(f"**LLM** `{settings.gemini_model}`")
        st.write(f"**Embeddings** `{settings.embed_model}`")
        st.write(f"**ANN candidates** {settings.top_k_ann}")
        st.write(f"**Chunks to LLM** {settings.top_k_final}")
        st.write(f"**Reranker** {'on' if settings.rerank_enabled else 'off'}")


def render_answer(ans) -> None:
    st.markdown(ans.text)

    if ans.citations:
        st.markdown("**Sources**")
        for c in ans.citations:
            st.markdown(f"- `{c.filename}` — page {c.page}")
    else:
        st.caption("No sources cited.")

    total = ans.timings_ms.get("total", 0)
    stages = " · ".join(
        f"{k} {ans.timings_ms[k]:.0f}ms"
        for k in ("embed", "search", "rerank", "generate")
        if k in ans.timings_ms
    )
    colour = "green" if total < 5000 else "red"
    st.markdown(f":{colour}[**{total:.0f} ms total**] &nbsp; <small>{stages}</small>",
                unsafe_allow_html=True)

    with st.expander(f"Retrieved chunks ({len(ans.hits)})"):
        for i, h in enumerate(ans.hits, 1):
            c = h.chunk
            pages = c.page_start if c.page_start == c.page_end else f"{c.page_start}–{c.page_end}"
            rr = f" · rerank {h.rerank_score:.2f}" if h.rerank_score is not None else ""
            ocr = " · 🔍 OCR" if c.via_ocr else ""
            st.markdown(
                f"**{i}. `{c.filename}` p.{pages}** — ANN {h.score:.3f}{rr} "
                f"· {c.token_count} tok{ocr}"
            )
            st.caption(c.text[:900] + ("…" if len(c.text) > 900 else ""))
            st.divider()


st.title("📚 PDF RAG Chatbot")

vectors = store.count()
sidebar(vectors)

if vectors == 0:
    st.warning("No chunks indexed yet. Run ingestion first:\n\n"
               "```\ndocker compose up -d\n"
               "uv run python scripts/fetch_corpus.py\n"
               "uv run python -m rag.ingest\n```")
    st.stop()

warm()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render_answer(m["answer"])

if q := st.chat_input("Ask something about the PDFs…"):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating…"):
            ans = pipeline.answer(q)
        render_answer(ans)
    st.session_state.messages.append({"role": "assistant", "answer": ans})

"""
Streamlit Banking Loan RAG Chatbot

Stack:
  - UI: Streamlit
  - Embeddings: OpenAI text-embedding-3-small
  - Vector DB: FAISS
  - LLM: DeepSeek (deepseek-chat)
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from loan_document import (
    DOCUMENT_ID,
    DOCUMENT_TITLE,
    LOAN_DOCUMENT_PAGES,
    get_full_document_text,
)
from rag_engine import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    LLM_MODEL,
    ask_loan_rag,
    build_faiss_index,
)

# Load .env locally (check app directory and parent folder if running from mission5)
_APP_DIR = Path(__file__).resolve().parent
for _env_candidate in (_APP_DIR / ".env", _APP_DIR.parent / ".env"):
    if _env_candidate.exists():
        load_dotenv(_env_candidate, override=False)

SAMPLE_QUESTIONS = [
    "What is the maximum LTV and origination fee for a USD 900,000 Home Horizon Mortgage?",
    "Compare prepayment penalties across Home Mortgage, Auto Drive, and FlexiCare Personal loans.",
    "What happens if a borrower misses an EMI and reaches 45 days or 95 days past due?",
    "Can a borrower get a payment holiday after job loss, and does interest still accrue?",
    "How can a borrower get interest rate discounts or fee waivers on Auto and Personal loans?",
    "Does Apex National Bank offer student education loans or gold loans? (Out-of-scope test)",
]


def _read_secret(name: str) -> str:
    """Safely read a key from Streamlit secrets or environment variables."""
    try:
        if name in st.secrets:
            val = str(st.secrets[name]).strip()
            if val:
                return val
    except Exception:
        # No secrets.toml locally is expected when using .env or sidebar input.
        pass
    return os.getenv(name, "").strip()


@st.cache_resource(show_spinner="Indexing 3-page loan policy into FAISS (text-embedding-3-small)...")
def get_cached_vector_store(_key_fingerprint: str, openai_api_key: str):
    """Build and cache the FAISS vector store across Streamlit reruns."""
    return build_faiss_index(openai_api_key)


def highlight_matches(text: str, query: str) -> str:
    """Highlight matching search terms in markdown for the document viewer."""
    if not query.strip():
        return text
    escaped = re.escape(query.strip())
    return re.sub(
        f"({escaped})",
        r"**`\1`**",
        text,
        flags=re.IGNORECASE,
    )


def render_chat_message_sources(sources: list[dict]) -> None:
    """Render retrieved FAISS chunks under an assistant message for grounding verification."""
    if not sources:
        return
    with st.expander(f"Verify Grounding — {len(sources)} Retrieved FAISS Excerpts", expanded=False):
        for idx, src in enumerate(sources, start=1):
            st.markdown(
                f"**Excerpt {idx} — {src['title']}** "
                f"`(FAISS L2 Distance: {src['score']:.4f})`"
            )
            st.code(src["content"], language="text")


def main() -> None:
    st.set_page_config(
        page_title="Apex Bank Loan RAG Chatbot",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    env_openai = _read_secret("OPENAI_API_KEY")
    env_deepseek = _read_secret("DEEPSEEK_API_KEY")

    with st.sidebar:
        st.title("🏦 Apex Loan RAG")
        st.caption("Domain: **Banking** · Sub-domain: **Loans**")

        st.markdown("### Stack Configuration")
        st.markdown(
            f"- **Embeddings:** `{EMBEDDING_MODEL}`\n"
            f"- **Vector Store:** `FAISS`\n"
            f"- **LLM:** `{LLM_MODEL}`\n"
            f"- **Document:** 3 hardcoded policy pages"
        )

        st.divider()
        st.markdown("### API Keys Status")
        st.write(
            f"{'✅' if env_openai else '⚠️'} OpenAI (Embeddings): "
            f"{'Configured' if env_openai else 'Missing'}"
        )
        st.write(
            f"{'✅' if env_deepseek else '⚠️'} DeepSeek (`deepseek-chat`): "
            f"{'Configured' if env_deepseek else 'Missing'}"
        )

        with st.expander("Override / Enter API Keys", expanded=not (env_openai and env_deepseek)):
            manual_openai = st.text_input(
                "OPENAI_API_KEY",
                type="password",
                placeholder="sk-...",
                help="Required for OpenAI text-embedding-3-small.",
            )
            manual_deepseek = st.text_input(
                "DEEPSEEK_API_KEY",
                type="password",
                placeholder="sk-...",
                help="Required for deepseek-chat answers.",
            )

        openai_key = manual_openai.strip() or env_openai
        deepseek_key = manual_deepseek.strip() or env_deepseek

        st.divider()
        st.markdown("### Retrieval Controls")
        top_k = st.slider(
            "Top-K FAISS chunks",
            min_value=2,
            max_value=8,
            value=4,
            help="Number of chunks retrieved from FAISS per question.",
        )
        temperature = st.slider(
            "LLM temperature",
            min_value=0.0,
            max_value=0.3,
            value=0.0,
            step=0.05,
            help="Keep at 0.0 for maximum factual grounding.",
        )

        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_question = None
            st.rerun()

        st.divider()
        st.info(
            "Use the **Full 3-Page Document** tab to read the source text "
            "directly and verify every citation."
        )

    st.title("🏦 Banking Loan Policy RAG Assistant")
    st.caption(
        f"**{DOCUMENT_TITLE}** (`{DOCUMENT_ID}`) · "
        f"Answers are strictly grounded in the 3-page policy indexed in FAISS."
    )

    if not openai_key or not deepseek_key:
        st.warning(
            "Please provide both `OPENAI_API_KEY` (for `text-embedding-3-small`) "
            "and `DEEPSEEK_API_KEY` (for `deepseek-chat`) in the sidebar, `.env`, "
            "or Streamlit Cloud Secrets to initialize the FAISS index and chat."
        )
        # Still allow viewing the hardcoded 3-page document even without keys!
        tab_doc, = st.tabs(["📄 Full 3-Page Document Viewer"])
        with tab_doc:
            for page in LOAN_DOCUMENT_PAGES:
                with st.expander(page["title"], expanded=True):
                    st.text(page["content"])
        return

    key_fingerprint = hashlib.sha256(openai_key.encode("utf-8")).hexdigest()[:16]
    try:
        vector_store, chunks = get_cached_vector_store(key_fingerprint, openai_key)
    except Exception as exc:
        st.error(f"Failed to build FAISS index with OpenAI embeddings: {exc}")
        return

    tab_chat, tab_doc, tab_index = st.tabs(
        [
            "💬 Loan Chatbot",
            "📄 Full 3-Page Document",
            "🔍 FAISS Index & Chunks",
        ]
    )

    with tab_chat:
        st.markdown("**Try an interesting question (click to ask):**")
        cols = st.columns(2)
        for idx, sample in enumerate(SAMPLE_QUESTIONS):
            with cols[idx % 2]:
                if st.button(sample, key=f"sample_q_{idx}", use_container_width=True):
                    st.session_state.pending_question = sample

        st.divider()

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    render_chat_message_sources(msg["sources"])

        typed_prompt = st.chat_input("Ask a question about Apex National Bank loans...")
        active_prompt = typed_prompt or st.session_state.pending_question
        st.session_state.pending_question = None

        if active_prompt:
            st.session_state.messages.append({"role": "user", "content": active_prompt})
            with st.chat_message("user"):
                st.markdown(active_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Searching FAISS & generating grounded answer with deepseek-chat..."):
                    try:
                        result = ask_loan_rag(
                            question=active_prompt,
                            vector_store=vector_store,
                            deepseek_api_key=deepseek_key,
                            top_k=top_k,
                            temperature=temperature,
                        )
                        answer_text = result["answer"]
                        serialized_sources = [
                            {
                                "page": s.page,
                                "title": s.title,
                                "content": s.content,
                                "score": s.score,
                            }
                            for s in result["sources"]
                        ]
                        st.markdown(answer_text)
                        render_chat_message_sources(serialized_sources)
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer_text,
                                "sources": serialized_sources,
                            }
                        )
                    except Exception as exc:
                        err_msg = f"Error calling DeepSeek / FAISS pipeline: {exc}"
                        st.error(err_msg)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": err_msg, "sources": []}
                        )

    with tab_doc:
        st.subheader("Full 3-Page Source Document (Ground Truth)")
        st.write(
            "Inspect the complete hardcoded policy below to verify that every chatbot "
            "answer is 100% grounded in the source text."
        )

        col_search, col_dl = st.columns([3, 1])
        with col_search:
            search_term = st.text_input(
                "Search inside document",
                placeholder="e.g., prepayment, ABLR, 90, moratorium, cooling-off...",
            )
        with col_dl:
            st.write("")
            st.download_button(
                "⬇️ Download .txt",
                data=get_full_document_text().strip(),
                file_name="apex_national_bank_loan_policy_3pages.txt",
                mime="text/plain",
                use_container_width=True,
            )

        for page in LOAN_DOCUMENT_PAGES:
            content = page["content"]
            match_count = (
                len(re.findall(re.escape(search_term.strip()), content, flags=re.IGNORECASE))
                if search_term.strip()
                else 0
            )
            label = page["title"]
            if search_term.strip():
                label += f" — {match_count} match(es)"
            with st.expander(label, expanded=True):
                if search_term.strip():
                    st.markdown(highlight_matches(content, search_term).replace("\n", "  \n"))
                else:
                    st.code(content, language="text")

    with tab_index:
        st.subheader("FAISS Vector Index & Chunk Inspector")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pages", len(LOAN_DOCUMENT_PAGES))
        m2.metric("Indexed Chunks", len(chunks))
        m3.metric("Chunk Size / Overlap", f"{CHUNK_SIZE} / {CHUNK_OVERLAP}")
        m4.metric("Embedding Dim", "1536")

        st.markdown("#### Test Raw Semantic Retrieval (No LLM)")
        raw_query = st.text_input(
            "Enter a query to inspect top FAISS matches directly",
            placeholder="e.g., What is the penalty for early personal loan closure?",
        )
        if raw_query.strip():
            hits = vector_store.similarity_search_with_score(raw_query.strip(), k=top_k)
            for rank, (doc, score) in enumerate(hits, start=1):
                st.markdown(
                    f"**Rank #{rank} | Page {doc.metadata.get('page')} "
                    f"| Chunk #{doc.metadata.get('chunk_id')} "
                    f"| L2 Distance: `{score:.4f}`**"
                )
                st.code(doc.page_content, language="text")

        st.divider()
        st.markdown("#### All Indexed Chunks")
        for chunk in chunks:
            cid = chunk.metadata.get("chunk_id")
            pg = chunk.metadata.get("page")
            with st.expander(
                f"Chunk #{cid} — Page {pg} ({len(chunk.page_content)} chars)",
                expanded=False,
            ):
                st.code(chunk.page_content, language="text")


if __name__ == "__main__":
    main()

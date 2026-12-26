"""LocalDoc RAG — private, fully local Streamlit UI."""

from __future__ import annotations

import logging
from typing import Any

import streamlit as st

from src.config import get_settings
from src.ingestion import (
    IngestionError,
    delete_document,
    ingest_bytes,
    list_documents,
)
from src.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaError,
    OllamaTimeoutError,
)
from src.opensearch_store import OpenSearchStore
from src.rag import RAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="LocalDoc RAG", layout="wide")


@st.cache_resource
def _get_store() -> OpenSearchStore:
    return OpenSearchStore(get_settings())


def _ensure_store_setup(store: OpenSearchStore, os_ok: bool) -> bool:
    if not os_ok:
        st.session_state["store_initialized"] = False
        return False
    if st.session_state.get("store_initialized"):
        return True
    try:
        store.setup()
        st.session_state["store_initialized"] = True
        return True
    except Exception:
        logger.exception("Failed to initialize OpenSearch index/pipeline")
        return False


def _format_sources(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return ""
    parts = []
    for item in sources:
        pages = ", ".join(f"p.{p}" for p in item.get("pages", []))
        parts.append(f"`{item['filename']}` ({pages})")
    return " · ".join(parts)


def _render_answer_footer(
    sources: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    rewritten_query: str | None = None,
    original_query: str | None = None,
) -> None:
    if sources:
        st.caption(f"**Sources:** {_format_sources(sources)}")
    if chunks or (rewritten_query and original_query and rewritten_query != original_query):
        with st.expander("Retrieved chunks (debug)", expanded=False):
            if rewritten_query and original_query and rewritten_query != original_query:
                st.markdown(f"**Rewritten query:** `{rewritten_query}`")
            for idx, chunk in enumerate(chunks, start=1):
                st.markdown(
                    f"**[{idx}] {chunk.get('filename', 'unknown')} "
                    f"(p.{chunk.get('page', 1)})** — score: `{chunk.get('score', 0.0):.4f}`"
                )
                st.text(chunk.get("text", ""))
                if idx < len(chunks):
                    st.divider()


def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("confirm_delete_doc_id", None)
    st.session_state.setdefault("store_initialized", False)


def _render_sidebar(
    settings,
    os_ok: bool,
    ollama_ok: bool,
    model_ok: bool,
    current_model: str,
) -> tuple[str, float, int]:
    with st.sidebar:
        st.title("LocalDoc RAG")
        st.caption("100% local · hybrid BM25 + vector search")
        st.divider()

        st.subheader("Services")
        st.markdown(f"{'✅' if os_ok else '❌'} OpenSearch (`{settings.opensearch_host}:{settings.opensearch_port}`)")
        if ollama_ok and model_ok:
            st.markdown(f"✅ Ollama (`{current_model}`)")
        elif ollama_ok and not model_ok:
            st.markdown(f"⚠️ Ollama reachable, missing `{current_model}`")
        else:
            st.markdown(f"❌ Ollama (`{current_model}`)")

        st.divider()
        st.subheader("Settings")
        model_name = st.text_input(
            "Ollama model",
            value=settings.ollama_model,
            key="model_input",
            help="Use `llama3.2:3b` on 8 GB RAM machines.",
        ).strip() or settings.ollama_model
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=float(min(max(settings.llm_temperature, 0.0), 1.0)),
            step=0.05,
        )
        context_chunks = st.slider(
            "Context chunks",
            min_value=2,
            max_value=10,
            value=int(min(max(settings.context_chunks, 2), 10)),
            step=1,
        )

        st.divider()
        if st.button("Clear chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    return model_name, temperature, context_chunks


def _render_chat_tab(
    pipeline: RAGPipeline,
    os_ok: bool,
    ollama_ok: bool,
    model_ok: bool,
    model_name: str,
    temperature: float,
    context_chunks: int,
    doc_count: int,
) -> None:
    if not os_ok:
        st.info("Chat is disabled until OpenSearch is running (`docker compose up -d`).")
    elif doc_count == 0:
        st.info(
            "No documents are indexed yet. Upload PDF, TXT, MD, or DOCX files in the **Documents** tab."
        )
    elif not ollama_ok:
        st.info(
            f"Ollama isn't reachable. Start Ollama and run `ollama pull {model_name}` to chat."
        )
    elif not model_ok:
        st.info(f"Pull the model first: `ollama pull {model_name}`.")

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_answer_footer(
                    msg.get("sources", []),
                    msg.get("chunks", []),
                    rewritten_query=msg.get("rewritten_query"),
                    original_query=msg.get("original_query"),
                )

    chat_disabled = not (os_ok and ollama_ok and model_ok and doc_count > 0)
    prompt = st.chat_input(
        "Ask a question about your documents...",
        disabled=chat_disabled,
    )
    if not prompt:
        return

    prior_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state["messages"]
    ]
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""
        sources: list[dict[str, Any]] = []
        chunks: list[dict[str, Any]] = []
        rewritten_query: str | None = None

        try:
            response = pipeline.answer(
                question=prompt,
                history=prior_history,
                model=model_name,
                temperature=temperature,
                context_chunks=context_chunks,
            )
            rewritten_query = response.rewritten_query
            sources = response.sources
            chunks = response.chunks

            if response.static_answer is not None:
                full_answer = response.static_answer
                placeholder.markdown(full_answer)
            elif response.token_stream is not None:
                for token in response.token_stream:
                    full_answer += token
                    placeholder.markdown(full_answer + "▌")
                placeholder.markdown(full_answer)
        except OllamaTimeoutError as exc:
            logger.warning("Ollama timeout: %s", exc)
            if full_answer:
                placeholder.markdown(full_answer)
            st.warning(str(exc))
        except (OllamaConnectionError, OllamaError) as exc:
            logger.warning("Ollama error: %s", exc)
            if full_answer:
                placeholder.markdown(full_answer)
            st.error(str(exc))
        except Exception:
            logger.exception("Unexpected error during chat generation")
            if full_answer:
                placeholder.markdown(full_answer)
            st.error(
                "Something went wrong while generating the answer. Check the terminal logs for details."
            )

        _render_answer_footer(
            sources,
            chunks,
            rewritten_query=rewritten_query,
            original_query=prompt,
        )

    if full_answer:
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": full_answer,
                "sources": sources,
                "chunks": chunks,
                "rewritten_query": rewritten_query,
                "original_query": prompt,
            }
        )


def _render_documents_tab(settings, store: OpenSearchStore, os_ok: bool) -> None:
    st.subheader("Upload documents")
    st.caption(
        f"Supported formats: PDF, TXT, MD, DOCX · max {settings.max_upload_mb} MB per file"
    )

    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
        disabled=not os_ok,
    )

    if uploaded_files and st.button(
        "Ingest uploaded files", type="primary", disabled=not os_ok
    ):
        for uploaded in uploaded_files:
            with st.container(border=True):
                st.markdown(f"**{uploaded.name}**")
                status_box = st.empty()

                def on_progress(stage: str, detail: str, box=status_box) -> None:
                    box.caption(f"{stage.capitalize()}: {detail}")

                try:
                    data = uploaded.getvalue()
                    result = ingest_bytes(
                        filename=uploaded.name,
                        data=data,
                        store=store,
                        settings=settings,
                        progress_cb=on_progress,
                    )
                    status_box.empty()
                    if result.status == "indexed":
                        st.success(
                            f"Indexed **{result.chunks_created}** chunk(s) across "
                            f"**{result.pages}** page(s)."
                        )
                    elif result.status == "duplicate":
                        st.info("Already indexed — skipped re-embedding.")
                    else:
                        st.warning("No extractable text found in this document.")
                    for warning in result.warnings:
                        st.warning(warning)
                except IngestionError as exc:
                    status_box.empty()
                    st.error(str(exc))
                except Exception:
                    status_box.empty()
                    logger.exception("Failed ingesting %s", uploaded.name)
                    st.error(
                        f"Could not ingest `{uploaded.name}`. Check the terminal logs for details."
                    )

    st.divider()
    st.subheader("Indexed documents")
    if not os_ok:
        st.info("Start OpenSearch with `docker compose up -d` to view indexed documents.")
        return

    try:
        docs = list_documents(store)
    except Exception:
        logger.exception("Failed listing documents")
        st.error("Failed to list indexed documents. Check the terminal logs for details.")
        return

    if not docs:
        st.caption("No documents indexed yet.")
        return

    header_cols = st.columns([4, 1.2, 2.5, 1.8])
    header_cols[0].markdown("**Filename**")
    header_cols[1].markdown("**Chunks**")
    header_cols[2].markdown("**Ingested (UTC)**")
    header_cols[3].markdown("**Action**")

    confirm_id = st.session_state.get("confirm_delete_doc_id")
    for doc in docs:
        doc_id = doc["doc_id"]
        cols = st.columns([4, 1.2, 2.5, 1.8])
        cols[0].write(doc["filename"])
        cols[1].write(str(doc["chunks"]))
        ingested = (doc.get("ingested_at") or "").replace("T", " ").split(".")[0]
        cols[2].write(ingested or "—")

        if confirm_id == doc_id:
            yes_col, no_col = cols[3].columns(2)
            if yes_col.button("Confirm", key=f"confirm_del_{doc_id}", type="primary"):
                try:
                    delete_document(doc_id, store, data_dir=settings.data_dir)
                    st.session_state["confirm_delete_doc_id"] = None
                    st.rerun()
                except Exception:
                    logger.exception("Failed deleting doc %s", doc_id)
                    st.error("Delete failed. Check the terminal logs for details.")
            if no_col.button("Cancel", key=f"cancel_del_{doc_id}"):
                st.session_state["confirm_delete_doc_id"] = None
                st.rerun()
        else:
            if cols[3].button("Delete", key=f"del_{doc_id}"):
                st.session_state["confirm_delete_doc_id"] = doc_id
                st.rerun()


def _render_search_debug_tab(pipeline: RAGPipeline, settings, os_ok: bool) -> None:
    st.subheader("Hybrid search debug")
    if (settings.hybrid_fusion or "rrf").strip().lower() == "rrf":
        fusion_label = f"RRF (rank_constant=`{settings.rrf_rank_constant}`)"
    else:
        fusion_label = f"min_max — BM25: `{settings.bm25_weight}` · Vector: `{settings.vector_weight}`"
    st.caption(f"Fusion — {fusion_label} (no LLM call)")

    if not os_ok:
        st.info("Start OpenSearch with `docker compose up -d` to run searches.")
        return

    col_q, col_k = st.columns([4, 1])
    query = col_q.text_input(
        "Search query",
        placeholder="Enter a keyword or natural-language question",
        key="debug_search_query",
    )
    top_k = col_k.number_input(
        "Top K",
        min_value=1,
        max_value=50,
        value=min(settings.retrieval_candidates, 50),
        step=1,
    )

    if st.button("Search", type="primary") and query.strip():
        try:
            with st.spinner("Running hybrid search..."):
                hits = pipeline.search(query.strip(), size=int(top_k))
        except Exception:
            logger.exception("Hybrid search failed")
            st.error("Search failed. Check the terminal logs for details.")
            return

        if not hits:
            st.info("No matching chunks found.")
            return

        st.success(f"Returned {len(hits)} chunk(s).")
        for idx, hit in enumerate(hits, start=1):
            with st.expander(
                f"[{idx}] {hit['filename']} (p.{hit['page']}, chunk {hit['chunk_index']}) "
                f"— score {hit['score']:.4f}",
                expanded=idx <= 3,
            ):
                st.text(hit["text"])


def main() -> None:
    _init_state()
    settings = get_settings()
    store = _get_store()

    os_ok = store.health()
    if os_ok:
        os_ok = _ensure_store_setup(store, os_ok)

    active_model = st.session_state.get("model_input", settings.ollama_model).strip() or settings.ollama_model
    ollama = OllamaClient(
        base_url=settings.ollama_base_url,
        model=active_model,
        think=settings.llm_think,
    )
    ollama_ok, model_ok = ollama.check_model(active_model)

    model_name, temperature, context_chunks = _render_sidebar(
        settings, os_ok, ollama_ok, model_ok, active_model
    )
    if model_name != active_model:
        ollama.model = model_name
        ollama_ok, model_ok = ollama.check_model(model_name)

    if not os_ok:
        st.error(
            "OpenSearch is not reachable — start it with `docker compose up -d` and wait for it to become healthy."
        )
    if not ollama_ok:
        st.warning(
            f"Ollama is not reachable — install from https://ollama.com, start it, and run `ollama pull {model_name}`."
        )
    elif not model_ok:
        st.warning(
            f"Model `{model_name}` is not pulled locally — run `ollama pull {model_name}`."
        )

    doc_count = 0
    if os_ok:
        try:
            doc_count = len(list_documents(store))
        except Exception:
            logger.exception("Failed counting indexed documents")

    pipeline = RAGPipeline(settings=settings, store=store, ollama=ollama)

    tab_chat, tab_docs, tab_debug = st.tabs(["Chat", "Documents", "Search debug"])
    with tab_chat:
        _render_chat_tab(
            pipeline,
            os_ok,
            ollama_ok,
            model_ok,
            model_name,
            temperature,
            context_chunks,
            doc_count,
        )
    with tab_docs:
        _render_documents_tab(settings, store, os_ok)
    with tab_debug:
        _render_search_debug_tab(pipeline, settings, os_ok)


if __name__ == "__main__":
    main()

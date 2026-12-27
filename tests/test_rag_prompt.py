"""Unit tests for prompt contract, context budget, overlap dedup, and RAG flow."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings
from src.embeddings import BGE_QUERY_PREFIX, _needs_bge_prefix
from src.rag import (
    NO_ANSWER_TEXT,
    NO_DOCS_TEXT,
    RAGPipeline,
    _normalize_citations_stream,
    assemble_context,
    build_messages,
    extract_sources,
    normalize_citations_text,
    rewrite_question,
)


def _chunk(doc_id: str, filename: str, page: int, text: str, score: float = 0.9):
    return {
        "chunk_id": f"{doc_id}-{page}-{hash(text)}",
        "doc_id": doc_id,
        "filename": filename,
        "page": page,
        "chunk_index": 0,
        "text": text,
        "score": score,
    }


def test_build_messages_enforces_prompt_contract():
    chunks = [
        _chunk("d1", "policy.pdf", 3, "Backups run nightly at 02:00 UTC."),
        _chunk("d2", "ops.md", 1, "On-call responds within 15 minutes."),
    ]
    history = [
        {"role": "user", "content": f"old q {i}"} if i % 2 == 0 else {"role": "assistant", "content": f"old a {i}"}
        for i in range(16)
    ]

    messages = build_messages("When do backups run?", chunks, history=history)
    assert len(messages) == 2
    system_msg = messages[0]["content"]
    user_msg = messages[1]["content"]

    assert messages[0]["role"] == "system"
    assert "ONLY from the numbered context passages" in system_msg
    assert "[filename, p.3]" in system_msg
    assert NO_ANSWER_TEXT in system_msg
    assert "Do not substitute a general or default rule" in system_msg

    assert "[1] policy.pdf (p.3): Backups run nightly at 02:00 UTC." in user_msg
    assert "[2] ops.md (p.1): On-call responds within 15 minutes." in user_msg
    assert "Question: When do backups run?" in user_msg
    assert "NOT sources" in user_msg
    # Only last 6 turns (12 messages): indices 4..15 included, 0..3 excluded
    assert "old q 0" not in user_msg
    assert "old q 4" in user_msg
    assert "old a 15" in user_msg


def test_assemble_context_respects_chunk_limit_and_char_budget():
    candidates = [_chunk("d1", "a.txt", i, "A" * 60, score=1.0 - i * 0.1) for i in range(1, 6)]
    selected_by_chars = assemble_context(candidates, max_chunks=6, max_chars=150)
    assert len(selected_by_chars) == 2
    assert sum(len(c["text"]) for c in selected_by_chars) <= 150

    selected_by_count = assemble_context(candidates, max_chunks=3, max_chars=10000)
    assert len(selected_by_count) == 3


def test_assemble_context_deduplicates_high_overlap_same_doc_page():
    shared = "Kubernetes deployments manage stateless workloads reliably across nodes. " * 2
    c1 = _chunk("d1", "k8s.pdf", 2, shared + "First ending detail.", score=0.95)
    c2 = _chunk("d1", "k8s.pdf", 2, shared + "Second ending detail.", score=0.90)
    c3 = _chunk("d1", "k8s.pdf", 3, shared + "Different page.", score=0.85)

    selected = assemble_context([c1, c2, c3], max_chunks=6, max_chars=7000)
    assert len(selected) == 2
    assert selected[0]["page"] == 2
    assert selected[1]["page"] == 3


def test_extract_sources_groups_and_sorts_pages():
    chunks = [
        _chunk("d1", "b.pdf", 5, "x"),
        _chunk("d1", "b.pdf", 2, "y"),
        _chunk("d1", "b.pdf", 5, "z"),
        _chunk("d2", "a.txt", 1, "w"),
    ]
    sources = extract_sources(chunks)
    assert sources == [
        {"filename": "a.txt", "pages": [1]},
        {"filename": "b.pdf", "pages": [2, 5]},
    ]


def test_rewrite_question_falls_back_on_error():
    ollama = MagicMock()
    ollama.chat.side_effect = RuntimeError("connection refused")
    history = [{"role": "user", "content": "Tell me about Helios."}]

    result = rewrite_question("When was it launched?", history, ollama)
    assert result == "When was it launched?"


def test_rag_pipeline_empty_index_and_empty_search_skip_llm():
    settings = Settings()
    store = MagicMock()
    ollama = MagicMock()
    embed_fn = MagicMock(return_value=[0.1, 0.2])

    # Empty index
    store.count_chunks.return_value = 0
    pipeline = RAGPipeline(settings=settings, store=store, ollama=ollama, embed_query_fn=embed_fn)
    res_no_docs = pipeline.answer("Anything?")
    assert res_no_docs.static_answer == NO_DOCS_TEXT
    ollama.chat_stream.assert_not_called()
    embed_fn.assert_not_called()

    # Non-empty index, zero retrieval hits
    store.count_chunks.return_value = 10
    store.hybrid_search.return_value = []
    res_empty = pipeline.answer("Something unrelated?")
    assert res_empty.static_answer == NO_ANSWER_TEXT
    ollama.chat_stream.assert_not_called()


def test_bge_prefix_detection():
    assert _needs_bge_prefix("BAAI/bge-small-en-v1.5") is True
    assert _needs_bge_prefix("BAAI/bge-base-en-v1.5") is True
    assert _needs_bge_prefix("all-MiniLM-L6-v2") is False
    assert BGE_QUERY_PREFIX.startswith("Represent this sentence")


def test_normalize_citations_text_and_stream():
    chunks = [
        _chunk("d1", "Very-Long-Book-Title-6th-Edition.pdf", 206, "URLify prose"),
        _chunk("d2", "ops.md", 1, "On-call SLA"),
    ]
    sample = (
        "Edit backwards [1], and page [1, p.206] or [1] Very-Long-Book-Title-6th-Edition.pdf (p.206). "
        "Multiple [1, 2]. Keep arr[1], `[1]`, [1](https://example.com), and ```py\nx = arr[1]\n``` intact."
    )
    expected = (
        "Edit backwards [Very-Long-Book-Title-6th-Edition.pdf, p.206], "
        "and page [Very-Long-Book-Title-6th-Edition.pdf, p.206] "
        "or [Very-Long-Book-Title-6th-Edition.pdf, p.206]. "
        "Multiple [Very-Long-Book-Title-6th-Edition.pdf, p.206], [ops.md, p.1]. "
        "Keep arr[1], `[1]`, [1](https://example.com), and ```py\nx = arr[1]\n``` intact."
    )
    assert normalize_citations_text(sample, chunks) == expected

    # Token-by-token streaming (worst case: 3-char chunks)
    tokens = [sample[i : i + 3] for i in range(0, len(sample), 3)]
    streamed = "".join(_normalize_citations_stream(iter(tokens), chunks))
    assert streamed == expected


def test_ollama_resolve_think_auto_detects_model_capabilities():
    from unittest.mock import patch

    from src.ollama_client import OllamaClient

    fake_resp = MagicMock()
    fake_resp.json.return_value = {
        "models": [
            {"name": "qwen3:8b", "capabilities": ["completion", "tools", "thinking"]},
            {"name": "qwen2.5:7b", "capabilities": ["completion", "tools"]},
        ]
    }
    client = OllamaClient(model="qwen3:8b", think="auto")
    with patch("src.ollama_client.requests.get", return_value=fake_resp) as get_mock:
        assert client.resolve_think() is True
        assert client.resolve_think(model="qwen2.5:7b") is False
        assert get_mock.call_count == 2
    assert client.resolve_think(think=False) is False
    assert client.resolve_think(think=True, model="qwen2.5:7b") is True


def test_settings_llm_think_normalizes_auto_and_bool():
    assert Settings().llm_think == "auto"
    assert Settings(llm_think=True).llm_think == "true"
    assert Settings(llm_think="false").llm_think == "false"


def test_ollama_client_passes_think_false_by_default():
    from unittest.mock import patch

    from src.ollama_client import OllamaClient

    client = OllamaClient(model="qwen3:8b", think=False)
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {"message": {"content": "ok"}}
    with patch("src.ollama_client.requests.post", return_value=fake_resp) as post_mock:
        assert client.chat([{"role": "user", "content": "hi"}]) == "ok"
    assert post_mock.call_args.kwargs["json"]["think"] is False

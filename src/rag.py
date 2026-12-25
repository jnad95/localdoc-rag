"""Retrieval-augmented generation orchestration and prompt construction."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Callable, Iterator, Optional

from .config import Settings, get_settings
from .embeddings import embed_query as default_embed_query
from .ollama_client import OllamaClient
from .opensearch_store import OpenSearchStore

logger = logging.getLogger(__name__)

NO_ANSWER_TEXT = "I couldn't find that in your documents."
NO_DOCS_TEXT = (
    "No documents are indexed yet. Upload a document in the Documents tab first."
)

SYSTEM_PROMPT = (
    "You are a precise assistant answering questions about the user's documents. "
    "Answer ONLY from the numbered context passages below. Cite every factual claim "
    "with its source like [filename, p.3]. If the context does not contain the "
    "answer, reply exactly: 'I couldn't find that in your documents.' Never invent "
    "facts, filenames, or page numbers."
)

REWRITE_SYSTEM_PROMPT = (
    "Rewrite the user's latest question into a single standalone search query using "
    "the conversation history. Resolve pronouns and references. Do NOT answer the "
    "question. Output only the rewritten question."
)

OVERLAP_DEDUP_THRESHOLD = 0.70
MAX_HISTORY_TURNS = 6


@dataclass
class RAGResponse:
    rewritten_query: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    chunks: list[dict[str, Any]] = field(default_factory=list)
    all_candidates: list[dict[str, Any]] = field(default_factory=list)
    static_answer: Optional[str] = None
    token_stream: Optional[Iterator[str]] = None


def _recent_history(
    history: Optional[list[dict[str, str]]],
    max_turns: int = MAX_HISTORY_TURNS,
) -> list[dict[str, str]]:
    """Return up to the last `max_turns` user/assistant message pairs."""
    if not history:
        return []
    return history[-(max_turns * 2) :]


def _shared_text_ratio(a: str, b: str) -> float:
    """Return fraction of the shorter text shared with the other chunk."""
    na = " ".join(a.split())
    nb = " ".join(b.split())
    if not na or not nb:
        return 0.0
    shorter = min(len(na), len(nb))
    matcher = SequenceMatcher(None, na, nb, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / shorter


def assemble_context(
    candidates: list[dict[str, Any]],
    max_chunks: int = 6,
    max_chars: int = 7000,
    overlap_threshold: float = OVERLAP_DEDUP_THRESHOLD,
) -> list[dict[str, Any]]:
    """Select top non-overlapping chunks within chunk count and character budgets."""
    selected: list[dict[str, Any]] = []
    total_chars = 0

    for candidate in candidates:
        if len(selected) >= max_chunks:
            break
        text = candidate.get("text", "")
        if not text:
            continue

        is_dup = False
        for existing in selected:
            if (
                existing.get("doc_id") == candidate.get("doc_id")
                and existing.get("page") == candidate.get("page")
                and _shared_text_ratio(existing.get("text", ""), text)
                > overlap_threshold
            ):
                is_dup = True
                break
        if is_dup:
            continue

        if total_chars + len(text) > max_chars:
            if selected:
                break
            trimmed = dict(candidate)
            trimmed["text"] = text[:max_chars]
            selected.append(trimmed)
            break

        selected.append(candidate)
        total_chars += len(text)

    return selected


def format_context_passages(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks as numbered context passages."""
    parts: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        filename = chunk.get("filename", "unknown")
        page = chunk.get("page", 1)
        text = chunk.get("text", "")
        parts.append(f"[{idx}] {filename} (p.{page}): {text}")
    return "\n\n".join(parts)


def build_messages(
    question: str,
    chunks: list[dict[str, Any]],
    history: Optional[list[dict[str, str]]] = None,
    max_turns: int = MAX_HISTORY_TURNS,
) -> list[dict[str, str]]:
    """Build the grounded system + user message list per the exact prompt contract."""
    context_block = format_context_passages(chunks)
    user_parts = [context_block, f"Question: {question}"]

    recent = _recent_history(history, max_turns=max_turns)
    if recent:
        convo_lines = []
        for msg in recent:
            role = "User" if msg.get("role") == "user" else "Assistant"
            content = msg.get("content", "").strip()
            if content:
                convo_lines.append(f"{role}: {content}")
        if convo_lines:
            user_parts.append(
                "---\nConversation history (for continuity only, NOT sources — do not cite):\n"
                + "\n".join(convo_lines)
            )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def extract_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return unique filenames with sorted page numbers used."""
    by_file: dict[str, set[int]] = {}
    for chunk in chunks:
        filename = chunk.get("filename", "unknown")
        page = int(chunk.get("page", 1))
        by_file.setdefault(filename, set()).add(page)
    return [
        {"filename": filename, "pages": sorted(pages)}
        for filename, pages in sorted(by_file.items())
    ]


def rewrite_question(
    question: str,
    history: Optional[list[dict[str, str]]],
    ollama: OllamaClient,
    model: Optional[str] = None,
    num_ctx: int = 8192,
) -> str:
    """Rewrite a follow-up question into a standalone query using recent history."""
    recent = _recent_history(history, max_turns=MAX_HISTORY_TURNS)
    if not recent:
        return question

    transcript = "\n".join(
        f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '')}"
        for m in recent
    )
    messages = [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Conversation:\n{transcript}\n\nLatest question: {question}",
        },
    ]
    try:
        rewritten = ollama.chat(
            messages,
            model=model,
            temperature=0.0,
            num_ctx=num_ctx,
        ).strip()
        rewritten = rewritten.strip('"').strip("'").strip()
        return rewritten if rewritten else question
    except Exception as exc:
        logger.warning("Question rewrite failed; using raw question: %s", exc)
        return question


class RAGPipeline:
    """Coordinates query rewrite, embedding, hybrid search, context assembly, and LLM."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        store: Optional[OpenSearchStore] = None,
        ollama: Optional[OllamaClient] = None,
        embed_query_fn: Callable[..., list[float]] = default_embed_query,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store if store is not None else OpenSearchStore(self.settings)
        self.ollama = (
            ollama
            if ollama is not None
            else OllamaClient(
                base_url=self.settings.ollama_base_url,
                model=self.settings.ollama_model,
            )
        )
        self.embed_query_fn = embed_query_fn

    def search(self, query: str, size: Optional[int] = None) -> list[dict[str, Any]]:
        """Embed query and run hybrid search without calling the LLM."""
        top_k = size if size is not None else self.settings.retrieval_candidates
        vector = self.embed_query_fn(query, model_name=self.settings.embedding_model)
        return self.store.hybrid_search(query, vector, size=top_k)

    def answer(
        self,
        question: str,
        history: Optional[list[dict[str, str]]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        context_chunks: Optional[int] = None,
    ) -> RAGResponse:
        """Prepare retrieval context and return a streaming RAGResponse."""
        if self.store.count_chunks() == 0:
            return RAGResponse(
                rewritten_query=question,
                static_answer=NO_DOCS_TEXT,
            )

        active_model = model or self.settings.ollama_model
        active_temp = (
            temperature if temperature is not None else self.settings.llm_temperature
        )
        max_chunks = (
            context_chunks
            if context_chunks is not None
            else self.settings.context_chunks
        )

        rewritten = rewrite_question(
            question,
            history,
            self.ollama,
            model=active_model,
            num_ctx=self.settings.llm_num_ctx,
        )
        candidates = self.search(rewritten, size=self.settings.retrieval_candidates)
        if not candidates:
            return RAGResponse(
                rewritten_query=rewritten,
                static_answer=NO_ANSWER_TEXT,
            )

        selected = assemble_context(
            candidates,
            max_chunks=max_chunks,
            max_chars=self.settings.context_max_chars,
        )
        if not selected:
            return RAGResponse(
                rewritten_query=rewritten,
                all_candidates=candidates,
                static_answer=NO_ANSWER_TEXT,
            )

        messages = build_messages(question, selected, history=history)
        stream = self.ollama.chat_stream(
            messages,
            model=active_model,
            temperature=active_temp,
            num_ctx=self.settings.llm_num_ctx,
        )
        return RAGResponse(
            rewritten_query=rewritten,
            sources=extract_sources(selected),
            chunks=selected,
            all_candidates=candidates,
            token_stream=stream,
        )

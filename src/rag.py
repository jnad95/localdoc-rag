"""Retrieval-augmented generation orchestration and prompt construction."""

from __future__ import annotations

import logging
import re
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
    "with its exact source in brackets like [filename, p.3] — for example, if a passage "
    "header says 'report.pdf (p.3)', cite [report.pdf, p.3]. Always write the actual "
    "filename, never the passage index. Match every condition, threshold, or exception "
    "strictly to the exact group or age range it applies to. If the question names a "
    "specific group, location, date, or item that is not explicitly mentioned in the "
    "context, or if the context only provides a general rule that does not cover it, "
    "reply exactly: 'I couldn't find that in your documents.' Do not substitute a "
    "general or default rule for an unmentioned specific case. Never "
    "invent facts, filenames, or page numbers."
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
            think=False,
        ).strip()
        rewritten = rewritten.strip('"').strip("'").strip()
        return rewritten if rewritten else question
    except Exception as exc:
        logger.warning("Question rewrite failed; using raw question: %s", exc)
        return question


_CITATION_WITH_HEADER_RE = re.compile(
    r"\[(?P<idx>\d+)\]\s+(?P<fname>[^\s\[\]\(\)]+)\s*\(p\.?\s*(?P<page>\d+)\)"
)
_CITATION_IDX_PAGE_RE = re.compile(r"\[(?P<idx>\d+)\s*,\s*p\.?\s*(?P<page>\d+)\]")
_CITATION_IDX_LIST_RE = re.compile(r"\[(?P<list>\d+(?:\s*,\s*\d+)*)\](?!\()")
_CODE_SPAN_SPLIT_RE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)


def normalize_citations_text(text: str, chunks: list[dict[str, Any]]) -> str:
    """Rewrite passage-index citation shortcuts into `[filename, p.N]` form.

    Preserves fenced/inline code, markdown links (`[1](url)`), and identifier
    indexing (`arr[1]`).
    """
    if not text or not chunks or "[" not in text:
        return text

    index_map: dict[int, tuple[str, int]] = {
        i: (str(c.get("filename", "unknown")), int(c.get("page", 1)))
        for i, c in enumerate(chunks, start=1)
    }

    def _replace_segment(seg: str) -> str:
        # 1. `[1] filename.pdf (p.23)` -> `[filename.pdf, p.23]`
        def _hdr(match: re.Match[str]) -> str:
            idx = int(match.group("idx"))
            if idx not in index_map:
                return match.group(0)
            fname, _ = index_map[idx]
            if match.group("fname") == fname:
                return f"[{fname}, p.{match.group('page')}]"
            return match.group(0)

        seg = _CITATION_WITH_HEADER_RE.sub(_hdr, seg)

        # 2. `[2, p.65]` -> `[filename_2, p.<chunk_2_page>]`
        def _idx_page(match: re.Match[str]) -> str:
            idx = int(match.group("idx"))
            if idx not in index_map:
                return match.group(0)
            fname, page = index_map[idx]
            return f"[{fname}, p.{page}]"

        seg = _CITATION_IDX_PAGE_RE.sub(_idx_page, seg)

        # 3. `[1]` or `[1, 2]` -> `[filename_1, p.P1]` (skip identifier indexing)
        def _idx_list(match: re.Match[str]) -> str:
            start = match.start()
            if start > 0 and (seg[start - 1].isalnum() or seg[start - 1] in "_)]"):
                return match.group(0)
            nums = [int(n.strip()) for n in match.group("list").split(",")]
            if not all(n in index_map for n in nums):
                return match.group(0)
            formatted = [f"[{index_map[n][0]}, p.{index_map[n][1]}]" for n in nums]
            return ", ".join(formatted)

        seg = _CITATION_IDX_LIST_RE.sub(_idx_list, seg)
        return seg

    parts = _CODE_SPAN_SPLIT_RE.split(text)
    out = [part if i % 2 == 1 else _replace_segment(part) for i, part in enumerate(parts)]
    return "".join(out)


def _normalize_citations_stream(
    token_stream: Iterator[str],
    chunks: list[dict[str, Any]],
) -> Iterator[str]:
    """Stream text while normalizing passage-index citations in complete chunks."""
    if not chunks:
        yield from token_stream
        return

    buffer = ""
    in_fence = False
    max_hold = max((len(str(c.get("filename", ""))) for c in chunks), default=0) + 32

    for token in token_stream:
        buffer += token
        # Toggle fence tracking safely by flushing on complete newlines or safe boundaries.
        while True:
            if "```" in buffer:
                fence_pos = buffer.find("```")
                if not in_fence:
                    yield normalize_citations_text(buffer[:fence_pos], chunks)
                    yield "```"
                    buffer = buffer[fence_pos + 3 :]
                    in_fence = True
                else:
                    yield buffer[: fence_pos + 3]
                    buffer = buffer[fence_pos + 3 :]
                    in_fence = False
                continue

            if in_fence:
                if len(buffer) > 3:
                    yield buffer[:-3]
                    buffer = buffer[-3:]
                break

            # Hold back from the last unmatched `[` or complete `[N]` until enough tail arrives.
            nl_pos = buffer.rfind("\n")
            if nl_pos != -1 and nl_pos > 0:
                safe_prefix = buffer[: nl_pos + 1]
                # Ensure no unclosed inline backtick inside safe_prefix
                if safe_prefix.count("`") % 2 == 0 and len(buffer) - nl_pos > 1:
                    yield normalize_citations_text(safe_prefix, chunks)
                    buffer = buffer[nl_pos + 1 :]
                    continue

            if "`" in buffer and buffer.count("`") % 2 == 1:
                break

            bracket_pos = buffer.rfind("[")
            if bracket_pos == -1:
                if len(buffer) > 3:
                    yield buffer[:-3]
                    buffer = buffer[-3:]
                break

            tail = buffer[bracket_pos:]
            if len(tail) >= max_hold:
                yield normalize_citations_text(buffer, chunks)
                buffer = ""
            elif bracket_pos > 1:
                # Keep one char before `[` so identifier indexing like `arr[1]` stays intact.
                prefix = buffer[: bracket_pos - 1]
                if prefix.count("`") % 2 == 0:
                    yield normalize_citations_text(prefix, chunks)
                    buffer = buffer[bracket_pos - 1 :]
            break

    if buffer:
        yield buffer if in_fence else normalize_citations_text(buffer, chunks)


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
                think=self.settings.llm_think,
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
            think=self.settings.llm_think,
        )
        return RAGResponse(
            rewritten_query=rewritten,
            sources=extract_sources(selected),
            chunks=selected,
            all_candidates=candidates,
            token_stream=_normalize_citations_stream(stream, selected),
        )

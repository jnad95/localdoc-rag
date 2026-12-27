"""Unit tests for text cleaning and recursive chunking rules."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion import (
    PageText,
    chunk_pages,
    chunk_text,
    clean_pages,
    compute_chunk_id,
)


def test_chunk_text_respects_size_and_never_splits_mid_word():
    words = [f"token{i:03d}" for i in range(120)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=140, overlap=30)

    assert len(chunks) > 1
    original_word_set = set(words)
    for chunk in chunks:
        assert len(chunk) <= 140
        for w in chunk.split():
            assert w in original_word_set, f"Mid-word split detected: {w!r}"


def test_chunk_text_produces_overlap_between_adjacent_chunks():
    sentences = [
        f"Sentence number {i} contains unique facts about telemetry module {i}."
        for i in range(25)
    ]
    text = " ".join(sentences)
    chunks = chunk_text(text, chunk_size=260, overlap=80)

    assert len(chunks) >= 3
    for prev, curr in zip(chunks, chunks[1:]):
        prev_words = set(prev.split())
        curr_words = set(curr.split())
        assert prev_words & curr_words, "Expected word overlap between adjacent chunks"


def test_chunk_text_prefers_paragraph_boundaries():
    p1 = "Alpha paragraph. " * 10
    p2 = "Beta paragraph. " * 10
    text = f"{p1.strip()}\n\n{p2.strip()}"
    chunks = chunk_text(text, chunk_size=220, overlap=20)

    assert len(chunks) == 2
    assert chunks[0].startswith("Alpha")
    assert "Beta" not in chunks[0]
    assert chunks[1].startswith("Beta") or "Beta paragraph." in chunks[1]


def test_chunk_pages_never_cross_page_boundaries():
    pages = [
        PageText(page=1, text="Page one unique content " * 10),
        PageText(page=2, text="Page two unique content " * 10),
    ]
    chunks = chunk_pages(pages, doc_id="doc123", filename="report.pdf", chunk_size=500, overlap=50)

    assert len(chunks) == 2
    assert chunks[0].page == 1
    assert "Page two" not in chunks[0].text
    assert chunks[1].page == 2
    assert "Page one" not in chunks[1].text


def test_chunk_pages_drops_tiny_chunks_unless_entire_doc_is_small():
    pages_mixed = [
        PageText(page=1, text="Tiny note."),
        PageText(page=2, text="Substantial content. " * 10),
    ]
    mixed_chunks = chunk_pages(pages_mixed, doc_id="d1", filename="a.pdf")
    assert len(mixed_chunks) == 1
    assert mixed_chunks[0].page == 2

    pages_small = [PageText(page=1, text="Short memo only.")]
    small_chunks = chunk_pages(pages_small, doc_id="d2", filename="b.txt")
    assert len(small_chunks) == 1
    assert small_chunks[0].text == "Short memo only."


def test_chunk_pages_merges_short_same_page_sections_instead_of_dropping():
    pages = [
        PageText(page=1, text="## Headline\n" + "Substantial headline content. " * 6),
        PageText(page=1, text="## Regional Revenue\nNorth America: $7.1M\nEMEA: $3.6M"),
        PageText(page=2, text="## Detailed Notes\n" + "Detailed note content. " * 8),
    ]
    chunks = chunk_pages(pages, doc_id="d3", filename="report.md")

    assert len(chunks) == 2
    assert "Regional Revenue" in chunks[0].text
    assert "$7.1M" in chunks[0].text
    assert "$3.6M" in chunks[0].text
    assert chunks[1].page == 2


def test_chunk_id_is_deterministic_sha256():
    cid1 = compute_chunk_id("doc", 2, 0, "hello world")
    cid2 = compute_chunk_id("doc", 2, 0, "hello world")
    cid3 = compute_chunk_id("doc", 2, 1, "hello world")
    assert cid1 == cid2
    assert cid1 != cid3
    assert len(cid1) == 64


def test_clean_pages_strips_repeated_headers_footers_and_control_chars():
    pages = [
        PageText(page=i, text=f"ACME Confidential\x00\n\nBody text for page {i}.\n\n\n\nFooter Note")
        for i in range(1, 6)
    ]
    cleaned = clean_pages(pages)
    assert len(cleaned) == 5
    for i, page in enumerate(cleaned, start=1):
        assert "ACME Confidential" not in page.text
        assert "Footer Note" not in page.text
        assert "\x00" not in page.text
        assert f"Body text for page {i}." in page.text


def test_clean_pages_collapses_double_spaces_and_dehyphenates_line_breaks():
    pages = [
        PageText(
            page=1,
            text="Big  O   time  and  soft-\nware  struc-\ntures  for severity-1\n\nSecond   para.",
        )
    ]
    cleaned = clean_pages(pages)
    assert cleaned[0].text == "Big O time and software structures for severity-1\n\nSecond para."

"""End-to-end smoke test against live OpenSearch and Ollama services."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.ingestion import delete_document, ingest_bytes
from src.ollama_client import OllamaClient
from src.opensearch_store import OpenSearchStore
from src.rag import NO_ANSWER_TEXT, RAGPipeline

SAMPLE_PATH = Path(__file__).resolve().parent / "sample_doc.txt"


def main() -> int:
    settings = get_settings()
    store = OpenSearchStore(settings)
    ollama = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
    )

    print("1. Checking OpenSearch health...")
    if not store.health():
        print("FAIL: OpenSearch is not reachable. Start it with `docker compose up -d`.")
        return 1
    store.setup()

    print("2. Checking Ollama health...")
    reachable, model_ok = ollama.check_model(settings.ollama_model)
    if not reachable:
        print("FAIL: Ollama is not reachable. Start Ollama and retry.")
        return 1
    if not model_ok:
        print(
            f"FAIL: Model '{settings.ollama_model}' is missing. "
            f"Run `ollama pull {settings.ollama_model}`."
        )
        return 1

    data = SAMPLE_PATH.read_bytes()
    with tempfile.TemporaryDirectory() as tmpdir:
        test_settings = settings.model_copy(update={"data_dir": Path(tmpdir)})
        print("3. Ingesting sample_doc.txt...")
        result = ingest_bytes(
            filename=SAMPLE_PATH.name,
            data=data,
            store=store,
            settings=test_settings,
        )
        assert result.status in {"indexed", "duplicate"}, f"Unexpected status: {result.status}"
        doc_id = result.doc_id
        print(f"   Status={result.status}, chunks={result.chunks_created}, doc_id={doc_id[:12]}")

        pipeline = RAGPipeline(settings=test_settings, store=store, ollama=ollama)

        try:
            print("4. Asking answerable question...")
            q1 = "Who is the site director for severity-1 outages, and what is the primary storage cluster name?"
            resp1 = pipeline.answer(q1, history=[])
            answer1 = (
                resp1.static_answer
                if resp1.static_answer is not None
                else "".join(resp1.token_stream or [])
            )
            print(f"   Answer: {answer1.strip()}")
            assert "Maya Lin" in answer1, f"Expected 'Maya Lin' in answer: {answer1!r}"
            assert "HELIOS-NORTH-7" in answer1, f"Expected 'HELIOS-NORTH-7' in answer: {answer1!r}"
            assert "sample_doc.txt" in answer1, f"Expected citation in answer: {answer1!r}"

            print("5. Asking unanswerable question...")
            q2 = "What is the secret recipe for sourdough croissants in Paris?"
            resp2 = pipeline.answer(q2, history=[])
            answer2 = (
                resp2.static_answer
                if resp2.static_answer is not None
                else "".join(resp2.token_stream or [])
            ).strip()
            print(f"   Answer: {answer2}")
            assert answer2 == NO_ANSWER_TEXT, (
                f"Expected exact no-answer sentence {NO_ANSWER_TEXT!r}, got {answer2!r}"
            )
        finally:
            print("6. Deleting sample_doc.txt...")
            deleted = delete_document(doc_id, store, data_dir=Path(tmpdir))
            print(f"   Deleted {deleted} chunk(s).")
            assert not store.doc_exists(doc_id), "Expected zero chunks remaining for sample_doc.txt"

    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

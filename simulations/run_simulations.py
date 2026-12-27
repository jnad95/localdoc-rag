"""Run reproducible end-to-end RAG simulations against live OpenSearch + Ollama.

Usage (from localdoc-rag/):
    .venv/bin/python simulations/run_simulations.py --seed --tag baseline
    .venv/bin/python simulations/run_simulations.py --tag after_fix --show-failures
    .venv/bin/python simulations/run_simulations.py --cleanup
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from simulations.seed_data import generate_seed_data
from src.config import get_settings
from src.ingestion import delete_document, ingest_bytes
from src.ollama_client import OllamaClient
from src.opensearch_store import OpenSearchStore
from src.rag import NO_ANSWER_TEXT, RAGPipeline

CASES_PATH = Path(__file__).resolve().parent / "cases.json"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
CITATION_RE = re.compile(r"\[([^\[\]]+?),\s*p\.?\s*(\d+)\]")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace(",", "")).strip()


def _has_group(answer: str, group: list[str]) -> bool:
    norm = _norm(answer)
    return any(_norm(term) in norm for term in group)


def _parse_citations(answer: str) -> list[tuple[str, int]]:
    return [(m.group(1).strip(), int(m.group(2))) for m in CITATION_RE.finditer(answer)]


def _grade(case: dict[str, Any], answer: str, citations: list[tuple[str, int]],
           known_files: set[str]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    stripped = answer.strip()

    if case.get("expect_no_answer"):
        if stripped != NO_ANSWER_TEXT:
            failures.append(f"expected exact no-answer sentence, got: {stripped[:240]!r}")
        if citations:
            failures.append("unexpected citations on no-answer response")
        return not failures, failures

    if not stripped or stripped == NO_ANSWER_TEXT:
        failures.append("empty or refused answer on answerable question")

    for key in sorted(k for k in case if k.startswith("must_contain_any")):
        group = case[key]
        flat = [term for item in group for term in (item if isinstance(item, list) else [item])]
        if not _has_group(stripped, flat):
            failures.append(f"missing any of {flat}")

    for pattern in case.get("must_match", []):
        if not re.search(pattern, stripped, flags=re.IGNORECASE | re.DOTALL):
            failures.append(f"regex did not match: {pattern}")

    for forbidden in case.get("must_not_contain", []):
        if _norm(forbidden) in _norm(stripped):
            failures.append(f"forbidden phrase present: {forbidden!r}")

    for required in case.get("must_cite", []):
        pair = (required["filename"], int(required["page"]))
        if pair not in citations:
            failures.append(f"missing citation {pair} (got {citations})")

    for fname, _ in citations:
        if fname not in known_files:
            failures.append(f"citation references unknown file {fname!r}")

    if re.search(r"\[\d+(?:\s*,\s*\d+)*\](?!\()", stripped):
        failures.append("leftover passage-index citation like [1]")

    return not failures, failures


def _retrieval_diagnostics(case: dict[str, Any], response: Any) -> dict[str, Any]:
    selected = response.chunks or []
    all_cand = response.all_candidates or []
    needles = case.get("evidence_needles", [])
    needle_hits: dict[str, dict[str, Any]] = {}
    for needle in needles:
        n = _norm(needle)
        in_selected = [f"{c['filename']}:p{c['page']}" for c in selected if n in _norm(c.get("text", ""))]
        in_cand = [f"{c['filename']}:p{c['page']}" for c in all_cand if n in _norm(c.get("text", ""))]
        needle_hits[needle] = {
            "in_context": in_selected[:3],
            "in_candidates": in_cand[:3],
        }
    return {
        "selected": [f"{c['filename']}:p{c['page']}" for c in selected],
        "needles": needle_hits,
        "rewritten_query": response.rewritten_query,
    }


def seed_documents(settings: Any, store: OpenSearchStore) -> dict[str, Any]:
    store.setup()
    tmpdir = Path(tempfile.mkdtemp(prefix="rag-sim-seed-"))
    files = generate_seed_data(tmpdir)
    sim_settings = settings.model_copy(update={"data_dir": tmpdir})
    seeded: dict[str, Any] = {}
    for filename, path in files.items():
        data = path.read_bytes()
        result = ingest_bytes(filename=filename, data=data, store=store, settings=sim_settings)
        seeded[filename] = {
            "doc_id": result.doc_id,
            "status": result.status,
            "chunks": result.chunks_created,
            "warnings": result.warnings,
        }
        print(f"  seed {filename:26s} -> {result.status:9s} chunks={result.chunks_created}")
    return {"tmpdir": str(tmpdir), "docs": seeded}


def cleanup_documents(seeded: dict[str, Any], store: OpenSearchStore) -> None:
    import shutil

    for filename, info in seeded["docs"].items():
        deleted = delete_document(info["doc_id"], store, data_dir=Path(seeded["tmpdir"]))
        print(f"  cleanup {filename:26s} -> deleted {deleted} chunks")
    shutil.rmtree(seeded["tmpdir"], ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", action="store_true", help="Generate and ingest seed documents")
    parser.add_argument("--cleanup", action="store_true", help="Delete seed documents after the run")
    parser.add_argument("--tag", default="run", help="Result file tag")
    parser.add_argument("--filter", default="", help="Filter cases by id or use_case substring")
    parser.add_argument("--show-failures", action="store_true", help="Print diagnostics for failed cases")
    parser.add_argument("--show-all", action="store_true", help="Print diagnostics for every case")
    args = parser.parse_args()

    settings = get_settings()
    store = OpenSearchStore(settings)
    if not store.health():
        print("FAIL: OpenSearch not reachable. Run `docker compose up -d`.")
        return 1
    ollama = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        think=settings.llm_think,
    )
    reachable, model_ok = ollama.check_model(settings.ollama_model)
    if not reachable or not model_ok:
        print(f"FAIL: Ollama not reachable or model '{settings.ollama_model}' missing.")
        return 1

    seeded: dict[str, Any] = {"tmpdir": "", "docs": {}}
    if args.seed:
        print("Seeding simulation documents...")
        seeded = seed_documents(settings, store)

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if args.filter:
        f = args.filter.lower()
        cases = [c for c in cases if f in c["id"].lower() or f in c["use_case"].lower()]

    known_files = {c["filename"] for c in store.list_docs()}
    pipeline = RAGPipeline(settings=settings, store=store, ollama=ollama)
    results: list[dict[str, Any]] = []
    passed = 0

    print(f"\nRunning {len(cases)} cases with model={settings.ollama_model}, "
          f"fusion={settings.hybrid_fusion}, chunk_size={settings.chunk_size_chars}, "
          f"context_chunks={settings.context_chunks}...")
    for case in cases:
        t0 = time.perf_counter()
        resp = pipeline.answer(case["question"], history=case.get("history", []))
        answer = (
            resp.static_answer
            if resp.static_answer is not None
            else "".join(resp.token_stream or [])
        )
        elapsed = round(time.perf_counter() - t0, 2)
        citations = _parse_citations(answer)
        ok, failures = _grade(case, answer, citations, known_files)
        passed += int(ok)
        diag = _retrieval_diagnostics(case, resp)
        record = {
            "id": case["id"],
            "use_case": case["use_case"],
            "question": case["question"],
            "passed": ok,
            "failures": failures,
            "answer": answer.strip(),
            "citations": citations,
            "elapsed_s": elapsed,
            "diagnostics": diag,
        }
        results.append(record)
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {case['id']:30s} {elapsed:5.1f}s  {answer.strip()[:110]}")
        if not ok and args.show_failures:
            print(f"         failures: {failures}")
            print(f"         retrieved: {diag['selected']}")
            for needle, hit in diag["needles"].items():
                if not hit["in_context"]:
                    print(f"         needle MISSING from context: {needle!r} -> candidates={hit['in_candidates']}")
            if diag["rewritten_query"] != case["question"]:
                print(f"         rewritten: {diag['rewritten_query']}")
        elif ok and args.show_all:
            print(f"         retrieved: {diag['selected']}")

    by_case: dict[str, list[bool]] = {}
    for r in results:
        by_case.setdefault(r["use_case"], []).append(r["passed"])
    summary = {
        "tag": args.tag,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": settings.ollama_model,
        "fusion": settings.hybrid_fusion,
        "bm25_weight": settings.bm25_weight,
        "vector_weight": settings.vector_weight,
        "chunk_size": settings.chunk_size_chars,
        "context_chunks": settings.context_chunks,
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "by_use_case": {k: {"passed": sum(v), "total": len(v)} for k, v in sorted(by_case.items())},
        "seeded_docs": seeded["docs"],
        "results": results,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{args.tag}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSUMMARY [{args.tag}]: {passed}/{len(results)} passed -> {out_path}")
    for uc, counts in summary["by_use_case"].items():
        print(f"  {uc:28s} {counts['passed']}/{counts['total']}")

    if args.cleanup and seeded["docs"]:
        print("\nCleaning up seeded documents...")
        cleanup_documents(seeded, store)

    return 0 if passed == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())

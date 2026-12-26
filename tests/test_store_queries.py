"""Unit tests for OpenSearch index, pipeline, and hybrid query JSON shapes."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings
from src.opensearch_store import (
    OpenSearchStore,
    build_hybrid_query,
    build_index_body,
    build_pipeline_body,
)


def test_index_mapping_matches_spec():
    settings = Settings(embedding_dim=384)
    body = build_index_body(settings)

    assert body["settings"]["index"]["knn"] is True
    assert body["settings"]["index"]["number_of_shards"] == 1
    assert body["settings"]["index"]["number_of_replicas"] == 0

    props = body["mappings"]["properties"]
    assert props["chunk_id"] == {"type": "keyword"}
    assert props["doc_id"] == {"type": "keyword"}
    assert props["filename"] == {"type": "keyword"}
    assert props["page"] == {"type": "integer"}
    assert props["chunk_index"] == {"type": "integer"}
    assert props["text"] == {"type": "text", "analyzer": "english"}
    assert props["ingested_at"] == {"type": "date"}
    emb = props["embedding"]
    assert emb["type"] == "knn_vector"
    assert emb["dimension"] == 384
    assert emb["method"]["name"] == "hnsw"
    assert emb["method"]["engine"] == "lucene"
    assert emb["method"]["space_type"] == "cosinesimil"
    assert emb["method"]["parameters"] == {"ef_construction": 128, "m": 16}


def test_pipeline_body_defaults_to_rrf_and_supports_min_max_weights():
    rrf_settings = Settings()
    rrf_body = build_pipeline_body(rrf_settings)
    rrf_proc = rrf_body["phase_results_processors"][0]["score-ranker-processor"]
    assert rrf_proc["combination"]["technique"] == "rrf"
    assert rrf_proc["combination"]["rank_constant"] == 60

    mm_settings = Settings(hybrid_fusion="min_max", bm25_weight=0.35, vector_weight=0.65)
    mm_body = build_pipeline_body(mm_settings)
    proc = mm_body["phase_results_processors"][0]["normalization-processor"]
    assert proc["normalization"]["technique"] == "min_max"
    assert proc["combination"]["technique"] == "arithmetic_mean"
    assert proc["combination"]["parameters"]["weights"] == [0.35, 0.65]


def test_hybrid_query_places_bm25_first_and_knn_second():
    vector = [0.25, -0.5, 0.75]
    query = build_hybrid_query("solar telemetry", vector, size=20)

    assert query["size"] == 20
    assert query["_source"] == [
        "chunk_id",
        "doc_id",
        "filename",
        "page",
        "chunk_index",
        "text",
    ]
    subqueries = query["query"]["hybrid"]["queries"]
    assert len(subqueries) == 2
    assert subqueries[0] == {"match": {"text": {"query": "solar telemetry"}}}
    assert subqueries[1] == {"knn": {"embedding": {"vector": vector, "k": 20}}}


def test_store_setup_and_hybrid_search_call_expected_endpoints():
    settings = Settings(
        opensearch_index="localdoc_chunks",
        opensearch_pipeline="hybrid-pipeline",
        retrieval_candidates=20,
        bm25_weight=0.4,
        vector_weight=0.6,
    )
    client = MagicMock()
    client.indices.exists.return_value = False
    client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_id": "c1",
                    "_score": 0.87,
                    "_source": {
                        "chunk_id": "c1",
                        "doc_id": "d1",
                        "filename": "doc.pdf",
                        "page": 2,
                        "chunk_index": 1,
                        "text": "Found passage.",
                    },
                }
            ]
        }
    }

    store = OpenSearchStore(settings=settings, client=client)
    store.setup()

    client.indices.create.assert_called_once()
    client.transport.perform_request.assert_called_once_with(
        "PUT",
        "/_search/pipeline/hybrid-pipeline",
        body=build_pipeline_body(settings),
    )

    hits = store.hybrid_search("passage", [0.1, 0.2])
    assert len(hits) == 1
    assert hits[0]["score"] == 0.87
    assert hits[0]["filename"] == "doc.pdf"
    assert hits[0]["page"] == 2
    search_call = client.search.call_args
    assert search_call.kwargs["index"] == "localdoc_chunks"
    assert search_call.kwargs["params"] == {"search_pipeline": "hybrid-pipeline"}
    assert search_call.kwargs["body"]["query"]["hybrid"]["queries"][0]["match"]["text"]["query"] == "passage"


def test_store_list_and_delete_docs():
    settings = Settings(opensearch_index="localdoc_chunks")
    client = MagicMock()
    client.indices.exists.return_value = True
    client.search.return_value = {
        "aggregations": {
            "docs": {
                "buckets": [
                    {
                        "key": "d1",
                        "doc_count": 4,
                        "filename": {"buckets": [{"key": "a.pdf"}]},
                        "ingested_at": {"value_as_string": "2026-12-26T00:00:00Z"},
                    }
                ]
            }
        }
    }
    client.delete_by_query.return_value = {"deleted": 4}

    store = OpenSearchStore(settings=settings, client=client)
    docs = store.list_docs()
    assert docs == [
        {
            "doc_id": "d1",
            "filename": "a.pdf",
            "chunks": 4,
            "ingested_at": "2026-12-26T00:00:00Z",
        }
    ]
    assert store.delete_doc("d1") == 4
    client.delete_by_query.assert_called_once_with(
        index="localdoc_chunks",
        body={"query": {"term": {"doc_id": "d1"}}},
        refresh=True,
    )

"""Direct OpenSearch client wrapper for hybrid BM25 + k-NN indexing and search."""

from __future__ import annotations

import logging
from typing import Any, Optional

from opensearchpy import OpenSearch, helpers

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

SOURCE_FIELDS = ["chunk_id", "doc_id", "filename", "page", "chunk_index", "text"]


def build_index_body(settings: Settings) -> dict[str, Any]:
    """Return the index settings and mapping JSON for localdoc chunks."""
    return {
        "settings": {
            "index": {
                "knn": True,
                "number_of_shards": 1,
                "number_of_replicas": 0,
            }
        },
        "mappings": {
            "properties": {
                "chunk_id": {"type": "keyword"},
                "doc_id": {"type": "keyword"},
                "filename": {"type": "keyword"},
                "page": {"type": "integer"},
                "chunk_index": {"type": "integer"},
                "text": {"type": "text", "analyzer": "english"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": settings.embedding_dim,
                    "method": {
                        "name": "hnsw",
                        "engine": "lucene",
                        "space_type": "cosinesimil",
                        "parameters": {"ef_construction": 128, "m": 16},
                    },
                },
                "ingested_at": {"type": "date"},
            }
        },
    }


def build_pipeline_body(settings: Settings) -> dict[str, Any]:
    """Return the hybrid search pipeline JSON.

    Uses reciprocal rank fusion (RRF) by default so narrow-band vector cosine
    scores do not drown exact BM25 matches. Set HYBRID_FUSION=min_max to use
    weighted min-max normalization instead (BM25 first, vector k-NN second).
    """
    fusion = (settings.hybrid_fusion or "rrf").strip().lower()
    if fusion == "rrf":
        return {
            "phase_results_processors": [
                {
                    "score-ranker-processor": {
                        "combination": {
                            "technique": "rrf",
                            "rank_constant": settings.rrf_rank_constant,
                        }
                    }
                }
            ]
        }
    return {
        "phase_results_processors": [
            {
                "normalization-processor": {
                    "normalization": {"technique": "min_max"},
                    "combination": {
                        "technique": "arithmetic_mean",
                        "parameters": {
                            "weights": [settings.bm25_weight, settings.vector_weight]
                        },
                    },
                }
            }
        ]
    }


def build_hybrid_query(
    query_text: str,
    query_vector: list[float],
    size: int,
) -> dict[str, Any]:
    """Return the OpenSearch hybrid query body (BM25 first, k-NN second)."""
    return {
        "size": size,
        "_source": list(SOURCE_FIELDS),
        "query": {
            "hybrid": {
                "queries": [
                    {"match": {"text": {"query": query_text}}},
                    {"knn": {"embedding": {"vector": query_vector, "k": size}}},
                ]
            }
        },
    }


def create_client(settings: Settings) -> OpenSearch:
    """Create a local-only OpenSearch client with security disabled."""
    return OpenSearch(
        hosts=[{"host": settings.opensearch_host, "port": settings.opensearch_port}],
        use_ssl=False,
        verify_certs=False,
        ssl_assert_hostname=False,
        ssl_show_warn=False,
        timeout=30,
        max_retries=1,
        retry_on_timeout=False,
    )


class OpenSearchStore:
    """Manages index, hybrid pipeline, bulk ingestion, search, and document lifecycle."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client if client is not None else create_client(self.settings)

    @property
    def index_name(self) -> str:
        return self.settings.opensearch_index

    @property
    def pipeline_name(self) -> str:
        return self.settings.opensearch_pipeline

    def health(self) -> bool:
        """Return True if OpenSearch responds to cluster health."""
        try:
            resp = self.client.cluster.health()
            return resp.get("status") in {"green", "yellow"}
        except Exception as exc:
            logger.debug("OpenSearch health check failed: %s", exc)
            return False

    def ensure_index(self) -> None:
        """Create the chunk index idempotently if it does not already exist."""
        if not self.client.indices.exists(index=self.index_name):
            self.client.indices.create(
                index=self.index_name,
                body=build_index_body(self.settings),
            )

    def ensure_pipeline(self) -> None:
        """Create or update the hybrid search pipeline so configured weights apply."""
        self.client.transport.perform_request(
            "PUT",
            f"/_search/pipeline/{self.pipeline_name}",
            body=build_pipeline_body(self.settings),
        )

    def setup(self) -> None:
        """Ensure both index and hybrid search pipeline exist."""
        self.ensure_index()
        self.ensure_pipeline()

    def doc_exists(self, doc_id: str) -> bool:
        """Return True if any chunk belonging to doc_id is already indexed."""
        if not self.client.indices.exists(index=self.index_name):
            return False
        body = {
            "size": 0,
            "query": {"term": {"doc_id": doc_id}},
            "track_total_hits": True,
        }
        resp = self.client.search(index=self.index_name, body=body)
        total = resp.get("hits", {}).get("total", 0)
        count = total.get("value", 0) if isinstance(total, dict) else int(total)
        return count > 0

    def bulk_index(self, chunks: list[dict[str, Any]], batch_size: int = 200) -> int:
        """Bulk-index chunk documents in batches; wait_for refresh on the final batch."""
        if not chunks:
            return 0
        total = len(chunks)
        indexed = 0
        for start in range(0, total, batch_size):
            batch = chunks[start : start + batch_size]
            is_last = start + batch_size >= total
            actions = [
                {
                    "_index": self.index_name,
                    "_id": chunk["chunk_id"],
                    "_source": chunk,
                }
                for chunk in batch
            ]
            refresh: Any = "wait_for" if is_last else False
            success, _ = helpers.bulk(
                self.client,
                actions,
                refresh=refresh,
                raise_on_error=True,
            )
            indexed += success
        return indexed

    def hybrid_search(
        self,
        query_text: str,
        query_vector: list[float],
        size: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Run a fused BM25 + k-NN hybrid search and return normalized hit dicts."""
        top_k = size if size is not None else self.settings.retrieval_candidates
        body = build_hybrid_query(query_text, query_vector, top_k)
        resp = self.client.search(
            index=self.index_name,
            body=body,
            params={"search_pipeline": self.pipeline_name},
        )
        hits = resp.get("hits", {}).get("hits", [])
        results: list[dict[str, Any]] = []
        for hit in hits:
            source = hit.get("_source", {})
            results.append(
                {
                    "chunk_id": source.get("chunk_id", hit.get("_id", "")),
                    "doc_id": source.get("doc_id", ""),
                    "filename": source.get("filename", ""),
                    "page": source.get("page", 1),
                    "chunk_index": source.get("chunk_index", 0),
                    "text": source.get("text", ""),
                    "score": float(hit.get("_score") or 0.0),
                }
            )
        return results

    def delete_doc(self, doc_id: str) -> int:
        """Delete all indexed chunks for a doc_id."""
        if not self.client.indices.exists(index=self.index_name):
            return 0
        resp = self.client.delete_by_query(
            index=self.index_name,
            body={"query": {"term": {"doc_id": doc_id}}},
            refresh=True,
        )
        return int(resp.get("deleted", 0))

    def list_docs(self) -> list[dict[str, Any]]:
        """Aggregate indexed documents with chunk counts and ingestion timestamps."""
        if not self.client.indices.exists(index=self.index_name):
            return []
        body = {
            "size": 0,
            "aggs": {
                "docs": {
                    "terms": {"field": "doc_id", "size": 10000},
                    "aggs": {
                        "filename": {
                            "terms": {"field": "filename", "size": 1},
                        },
                        "ingested_at": {"max": {"field": "ingested_at"}},
                    },
                }
            },
        }
        resp = self.client.search(index=self.index_name, body=body)
        buckets = resp.get("aggregations", {}).get("docs", {}).get("buckets", [])
        docs: list[dict[str, Any]] = []
        for bucket in buckets:
            filename_buckets = bucket.get("filename", {}).get("buckets", [])
            filename = filename_buckets[0]["key"] if filename_buckets else "unknown"
            ingested_at = bucket.get("ingested_at", {}).get("value_as_string", "")
            docs.append(
                {
                    "doc_id": bucket["key"],
                    "filename": filename,
                    "chunks": int(bucket["doc_count"]),
                    "ingested_at": ingested_at,
                }
            )
        docs.sort(key=lambda d: d.get("ingested_at") or "", reverse=True)
        return docs

    def count_chunks(self) -> int:
        """Return total number of chunks in the index."""
        if not self.client.indices.exists(index=self.index_name):
            return 0
        resp = self.client.count(index=self.index_name)
        return int(resp.get("count", 0))

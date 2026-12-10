import re
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class EnrichedChunk:
    chunk_id: str
    section_header: str
    text: str
    tenant_id: str
    dense_score: float


def sparse_keyword_score(query: str, text: str) -> float:
    q_terms = set(re.findall(r"[a-z0-9_]+", query.lower()))
    t_terms = set(re.findall(r"[a-z0-9_]+", text.lower()))
    if not q_terms:
        return 0.0
    return len(q_terms & t_terms) / len(q_terms)


def hybrid_rrf_search(
    query: str,
    chunks: List[EnrichedChunk],
    tenant_filter: Optional[str] = None,
    k_rrf: int = 60,
) -> List[tuple[float, EnrichedChunk]]:
    """Pre-filters by scalar tenant metadata, then fuses dense + sparse ranks via RRF (Days 34-35)."""
    filtered = [c for c in chunks if not tenant_filter or c.tenant_id == tenant_filter]

    dense_ranked = sorted(filtered, key=lambda c: c.dense_score, reverse=True)
    sparse_ranked = sorted(filtered, key=lambda c: sparse_keyword_score(query, c.text), reverse=True)

    dense_rank_map = {c.chunk_id: idx + 1 for idx, c in enumerate(dense_ranked)}
    sparse_rank_map = {c.chunk_id: idx + 1 for idx, c in enumerate(sparse_ranked)}

    fused: List[tuple[float, EnrichedChunk]] = []
    for c in filtered:
        rrf_score = (1.0 / (k_rrf + dense_rank_map[c.chunk_id])) + (1.0 / (k_rrf + sparse_rank_map[c.chunk_id]))
        fused.append((round(rrf_score, 5), c))

    fused.sort(key=lambda item: item[0], reverse=True)
    return fused


if __name__ == "__main__":
    corpus = [
        EnrichedChunk("c1", "Milvus Indexing", "Error code ERR_504 occurs when segment flush times out.", "org_a", 0.78),
        EnrichedChunk("c2", "RAG Overview", "Semantic search uses dense vector embeddings for meaning.", "org_a", 0.86),
        EnrichedChunk("c3", "Private Billing", "Error code ERR_504 billed at enterprise tier.", "org_b", 0.92),
    ]

    results = hybrid_rrf_search("How to fix ERR_504 timeout?", corpus, tenant_filter="org_a")
    for score, chunk in results:
        print(f"[{chunk.chunk_id} | RRF={score} | {chunk.section_header}] {chunk.text}")

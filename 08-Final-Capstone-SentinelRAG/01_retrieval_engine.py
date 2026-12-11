import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class KnowledgeChunk:
    chunk_id: str
    source_doc: str
    text: str
    vector: Dict[str, float]


def _text_to_tf_vector(text: str) -> Dict[str, float]:
    tokens = re.findall(r"[a-z0-9_]{2,}", text.lower())
    counts = Counter(tokens)
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {tok: cnt / norm for tok, cnt in counts.items()}


def _cosine_sparse(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    shared = set(vec_a.keys()) & set(vec_b.keys())
    return round(sum(vec_a[k] * vec_b[k] for k in shared), 4)


class ThresholdedRetriever:
    """Layer 1 (Day 57): Overlapping chunker + similarity-thresholded retriever with source citations."""

    def __init__(self, chunk_size: int = 24, overlap: int = 6, min_similarity: float = 0.15) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_similarity = min_similarity
        self.index: List[KnowledgeChunk] = []

    def ingest_document(self, source_doc: str, full_text: str) -> int:
        words = full_text.split()
        step = max(1, self.chunk_size - self.overlap)
        added = 0
        for idx, start in enumerate(range(0, len(words), step), start=1):
            slice_text = " ".join(words[start : start + self.chunk_size])
            cid = f"{source_doc}#c{idx}"
            self.index.append(
                KnowledgeChunk(
                    chunk_id=cid,
                    source_doc=source_doc,
                    text=slice_text,
                    vector=_text_to_tf_vector(slice_text),
                )
            )
            added += 1
        return added

    def retrieve(self, query: str, top_k: int = 2) -> List[tuple[float, KnowledgeChunk]]:
        q_vec = _text_to_tf_vector(query)
        scored: List[tuple[float, KnowledgeChunk]] = []
        for chunk in self.index:
            sim = _cosine_sparse(q_vec, chunk.vector)
            if sim >= self.min_similarity:
                scored.append((sim, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]


if __name__ == "__main__":
    retriever = ThresholdedRetriever(chunk_size=16, overlap=4, min_similarity=0.15)
    retriever.ingest_document(
        "enterprise_ai_policy.md",
        "All production RAG agents must enforce PII redaction before inference and maintain 99.9 percent SLA uptime with citation logging.",
    )
    hits = retriever.retrieve("What SLA uptime and PII rules apply to RAG agents?")
    for score, c in hits:
        print(f"[{c.chunk_id} | sim={score}] {c.text}")

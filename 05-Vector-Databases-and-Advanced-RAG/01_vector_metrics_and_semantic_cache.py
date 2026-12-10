import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
    return round(dot / (norm_a * norm_b), 4)


def l2_distance(a: List[float], b: List[float]) -> float:
    return round(math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))), 4)


@dataclass
class CacheEntry:
    prompt: str
    embedding: List[float]
    response: str


class SemanticLLMCache:
    """Caches LLM completions by prompt embedding similarity to slash latency & token burn (Day 28)."""

    def __init__(self, similarity_threshold: float = 0.92) -> None:
        self.threshold = similarity_threshold
        self.entries: List[CacheEntry] = []
        self.hits = 0
        self.misses = 0

    def lookup(self, query_embedding: List[float]) -> Optional[Tuple[float, str]]:
        best_score = -1.0
        best_resp: Optional[str] = None
        for entry in self.entries:
            score = cosine_similarity(query_embedding, entry.embedding)
            if score > best_score:
                best_score = score
                best_resp = entry.response

        if best_resp is not None and best_score >= self.threshold:
            self.hits += 1
            return best_score, best_resp

        self.misses += 1
        return None

    def store(self, prompt: str, embedding: List[float], response: str) -> None:
        self.entries.append(CacheEntry(prompt=prompt, embedding=embedding, response=response))


if __name__ == "__main__":
    v1 = [0.82, 0.45, 0.35]
    v2 = [0.80, 0.47, 0.37]
    print(f"Cosine Similarity: {cosine_similarity(v1, v2)} | L2 Distance: {l2_distance(v1, v2)}")

    cache = SemanticLLMCache(similarity_threshold=0.95)
    cache.store(
        prompt="How does HNSW speed up vector search?",
        embedding=[0.90, 0.30, 0.15],
        response="HNSW builds a multi-layer navigable small-world graph for sub-millisecond ANN recall.",
    )

    hit = cache.lookup([0.89, 0.32, 0.16])
    print("Cache Hit:", hit)
    miss = cache.lookup([0.10, 0.20, 0.95])
    print("Cache Miss:", miss)

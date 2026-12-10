import re
from typing import Dict


def route_query(query: str) -> str:
    """Classifies query intent across SQL, Vector RAG, or Direct LLM paths (Day 36)."""
    q = query.lower()
    if any(k in q for k in ("count", "average", "sum", "q3 revenue", "table")):
        return "SQL_STRUCTURED_DB"
    if any(k in q for k in ("policy", "sla", "milvus", "architecture", "error")):
        return "DENSE_VECTOR_RAG"
    return "DIRECT_LLM_CHAT"


def evaluate_rag_triad(query: str, retrieved_context: str, generated_answer: str) -> Dict[str, float]:
    """Computes lexical proxies for Context Relevance, Groundedness, and Answer Relevance (Day 37)."""
    tokenize = lambda s: set(re.findall(r"[a-z]{3,}", s.lower()))
    q_tokens = tokenize(query)
    c_tokens = tokenize(retrieved_context)
    a_tokens = tokenize(generated_answer)

    context_relevance = len(q_tokens & c_tokens) / max(1, len(q_tokens))
    groundedness = len(a_tokens & c_tokens) / max(1, len(a_tokens))
    answer_relevance = len(q_tokens & a_tokens) / max(1, len(q_tokens))

    return {
        "context_relevance": round(context_relevance, 3),
        "groundedness": round(groundedness, 3),
        "answer_relevance": round(answer_relevance, 3),
    }


if __name__ == "__main__":
    for sample_q in (
        "What is the average Q3 revenue per region?",
        "Explain the Milvus segment flush policy.",
        "Write a haiku about coding.",
    ):
        print(f"Query: '{sample_q}' -> Route: {route_query(sample_q)}")

    scores = evaluate_rag_triad(
        query="What is the Milvus flush policy?",
        retrieved_context="Calling flush seals growing memory buffers into immutable object storage segments.",
        generated_answer="Flush seals growing memory buffers into immutable storage segments.",
    )
    print("\nRAG Triad Evaluation:", scores)

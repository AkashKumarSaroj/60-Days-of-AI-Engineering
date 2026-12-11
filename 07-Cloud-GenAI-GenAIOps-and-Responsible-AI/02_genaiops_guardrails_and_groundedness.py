import re
from typing import Tuple


def pre_inference_guard(query: str) -> Tuple[bool, str]:
    """Blocks injection patterns and redacts PII before model invocation (Day 54)."""
    if re.search(r"(ignore previous instructions|reveal system prompt|bypass)", query.lower()):
        return False, "BLOCKED: Prompt injection attempt detected."

    sanitized = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[REDACTED_EMAIL]", query)
    sanitized = re.sub(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b", "[REDACTED_PHONE]", sanitized)
    return True, sanitized


def post_inference_groundedness_gate(
    draft_answer: str,
    retrieved_context: str,
    min_overlap: float = 0.50,
) -> Tuple[bool, float]:
    """Verifies lexical content overlap to catch ungrounded hallucinations (Day 54)."""
    tokenize = lambda s: set(re.findall(r"[a-z]{4,}", s.lower()))
    ans_tokens = tokenize(draft_answer)
    ctx_tokens = tokenize(retrieved_context)
    if not ans_tokens:
        return False, 0.0

    score = round(len(ans_tokens & ctx_tokens) / len(ans_tokens), 3)
    return score >= min_overlap, score


if __name__ == "__main__":
    ok, clean_q = pre_inference_guard("Check refund for user@domain.com on order 8821.")
    print("Pre-Guard:", ok, "|", clean_q)

    context = "Enterprise refunds are processed within five business days after manager approval."
    good_ans = "Refunds are processed within five business days following manager approval."
    hallucinated_ans = "Instant cryptocurrency cashback is credited automatically within ten seconds."

    print("Grounded Check (Valid)       :", post_inference_groundedness_gate(good_ans, context))
    print("Grounded Check (Hallucinated):", post_inference_groundedness_gate(hallucinated_ans, context))

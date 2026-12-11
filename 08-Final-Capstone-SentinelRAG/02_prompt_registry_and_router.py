import hashlib
import re
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class VersionedPrompt:
    version: str
    template: str
    sha256: str


class SentinelPromptRegistry:
    """Layer 2A (Day 58): Tracks prompt versions via SHA-256 hashes."""

    def __init__(self) -> None:
        self.templates: Dict[str, VersionedPrompt] = {}
        self.register(
            "v1.0",
            "Answer the question using context:\n{context}\nQuestion: {question}",
        )
        self.register(
            "v1.1",
            "SYSTEM: Ground every claim strictly in the cited chunks below. Abstain if missing.\n"
            "CONTEXT:\n{context}\nUSER QUERY: {question}",
        )

    def register(self, version: str, template: str) -> VersionedPrompt:
        digest = hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]
        vp = VersionedPrompt(version=version, template=template, sha256=digest)
        self.templates[version] = vp
        return vp

    def get(self, version: str = "v1.1") -> VersionedPrompt:
        return self.templates[version]


class AgenticToolRouter:
    """Layer 2B (Day 58): Deterministic router across Policy RAG, SLA/Cost Math, and Safe Abstain."""

    def route(self, query: str) -> Tuple[str, str]:
        q = query.lower()
        if any(term in q for term in ("cost", "tokens", "latency", "calculate", "sla budget")):
            return "sla_cost_calculator", "Detected deterministic numeric/SLA calculation intent."
        if any(term in q for term in ("policy", "pii", "sla", "retention", "fairness", "security")):
            return "policy_rag_search", "Detected enterprise governance/policy lookup intent."
        return "safe_abstain", "Query falls outside supported policy or SLA calculation boundaries."

    @staticmethod
    def run_cost_calculator(query: str) -> str:
        numbers = [int(n) for n in re.findall(r"\b\d+\b", query)]
        tokens = numbers[0] if numbers else 10000
        est_cost = round((tokens / 1000.0) * 0.002, 5)
        return f"Deterministic Estimate: {tokens} tokens at $0.002/1K = ${est_cost} USD."


if __name__ == "__main__":
    reg = SentinelPromptRegistry()
    router = AgenticToolRouter()
    active = reg.get("v1.1")
    print(f"Active Prompt: {active.version} (sha256={active.sha256})")

    for q in (
        "What is our PII retention policy?",
        "Calculate token cost for 25000 tokens.",
        "Who won yesterday's football match?",
    ):
        tool, reason = router.route(q)
        print(f"Query: '{q}' -> Tool: {tool} ({reason})")

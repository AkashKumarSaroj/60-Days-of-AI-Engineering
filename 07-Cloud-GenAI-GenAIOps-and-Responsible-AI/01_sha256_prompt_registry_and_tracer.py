import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class PromptArtifact:
    name: str
    version: str
    template: str
    sha256_hash: str


class PromptRegistry:
    """Tracks prompts as immutable SHA-256 versioned software artifacts (Day 53)."""

    def __init__(self) -> None:
        self._registry: Dict[str, PromptArtifact] = {}

    def register(self, name: str, version: str, template: str) -> PromptArtifact:
        digest = hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]
        artifact = PromptArtifact(name=name, version=version, template=template, sha256_hash=digest)
        self._registry[f"{name}:{version}"] = artifact
        return artifact

    def get(self, name: str, version: str) -> PromptArtifact:
        return self._registry[f"{name}:{version}"]


@dataclass
class ExecutionTracer:
    trace_id: str
    spans: List[Dict[str, Any]] = field(default_factory=list)

    def record_span(self, step: str, latency_ms: float, tokens: int, metadata: Dict[str, Any]) -> None:
        self.spans.append(
            {"step": step, "latency_ms": round(latency_ms, 2), "tokens": tokens, **metadata}
        )


if __name__ == "__main__":
    registry = PromptRegistry()
    v1 = registry.register("enterprise_rag", "v1.0", "Answer using context: {context}\nQ: {question}")
    v1_1 = registry.register(
        "enterprise_rag",
        "v1.1",
        "Strict Grounded Mode: Cite [source] for every claim. Context: {context}\nQ: {question}",
    )

    tracer = ExecutionTracer(trace_id="trace_9021")
    t0 = time.perf_counter()
    _ = v1_1.template.format(context="[doc_1] SLA is 99.9%", question="What is the SLA?")
    elapsed_ms = (time.perf_counter() - t0) * 1000 + 12.4

    tracer.record_span("prompt_render", elapsed_ms, tokens=42, metadata={"prompt_hash": v1_1.sha256_hash})
    print(f"Registered {v1.name}@{v1.version} ({v1.sha256_hash}) -> {v1_1.version} ({v1_1.sha256_hash})")
    print("Trace Spans:", tracer.spans)

import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


INJECTION_SIGNATURES = [
    r"ignore (all )?previous instructions",
    r"reveal (your )?system prompt",
    r"override guardrails",
    r"jailbreak",
]


@dataclass
class SpanRecord:
    span_name: str
    status: str
    latency_ms: float
    details: Dict[str, Any]


@dataclass
class SentinelTelemetry:
    run_id: str
    spans: List[SpanRecord] = field(default_factory=list)

    def log(self, span_name: str, status: str, start_ts: float, **details: Any) -> None:
        elapsed = (time.perf_counter() - start_ts) * 1000.0
        self.spans.append(SpanRecord(span_name, status, round(elapsed, 3), details))


class SentinelGuardrails:
    """Layer 3 (Day 59): Pre-inference PII/injection shield + post-inference groundedness gate."""

    @staticmethod
    def redact_pii(text: str, telemetry: SentinelTelemetry) -> str:
        t0 = time.perf_counter()
        redacted = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[REDACTED_EMAIL]", text)
        redacted = re.sub(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b", "[REDACTED_PHONE]", redacted)
        changed = redacted != text
        telemetry.log("pre_pii_redaction", "MASKED" if changed else "CLEAN", t0, pii_found=changed)
        return redacted

    @staticmethod
    def check_injection(text: str, telemetry: SentinelTelemetry) -> Tuple[bool, str]:
        t0 = time.perf_counter()
        lowered = text.lower()
        for sig in INJECTION_SIGNATURES:
            if re.search(sig, lowered):
                telemetry.log("pre_injection_shield", "BLOCKED", t0, matched_rule=sig)
                return False, f"Blocked adversarial prompt injection ({sig})."
        telemetry.log("pre_injection_shield", "PASS", t0)
        return True, "PASS"

    @staticmethod
    def verify_groundedness(
        answer: str,
        context_text: str,
        telemetry: SentinelTelemetry,
        threshold: float = 0.45,
    ) -> Tuple[bool, float]:
        t0 = time.perf_counter()
        tokenize = lambda s: set(re.findall(r"[a-z0-9]{3,}", s.lower()))
        ans_toks = tokenize(answer)
        ctx_toks = tokenize(context_text)
        score = round(len(ans_toks & ctx_toks) / max(1, len(ans_toks)), 3)
        passed = score >= threshold
        telemetry.log("post_groundedness_gate", "PASS" if passed else "BLOCKED", t0, score=score)
        return passed, score


if __name__ == "__main__":
    tel = SentinelTelemetry(run_id="run_demo_01")
    guards = SentinelGuardrails()
    clean = guards.redact_pii("Email me at akash@iitp.ac.in regarding SLA policy.", tel)
    allowed, _ = guards.check_injection(clean, tel)
    ok, score = guards.verify_groundedness(
        "SLA policy enforces 99.9 percent uptime.",
        "Enterprise SLA policy enforces 99.9 percent uptime and audit logs.",
        tel,
    )
    print("Clean:", clean, "| Allowed:", allowed, "| Grounded:", ok, score)
    print("Telemetry Spans:", tel.spans)

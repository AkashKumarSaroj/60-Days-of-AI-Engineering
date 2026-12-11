from dataclasses import dataclass
from typing import Dict


@dataclass
class GovernanceDecision:
    autonomy_mode: str
    escalate_to_human: bool
    reason: str


def evaluate_responsible_ai_gate(
    use_case_severity: str,
    subgroup_parity_gap: float,
    psi_drift_score: float,
    max_parity_gap: float = 0.05,
    max_psi: float = 0.20,
) -> GovernanceDecision:
    """Assigns deployment autonomy and triggers Human-in-the-Loop on fairness/drift breach (Days 55-56)."""
    severity = use_case_severity.lower()
    base_mode = {
        "low": "FULLY_AUTOMATED",
        "medium": "HUMAN_ON_THE_LOOP",
        "high": "HUMAN_IN_THE_LOOP",
    }.get(severity, "HUMAN_IN_THE_LOOP")

    breaches = []
    if subgroup_parity_gap > max_parity_gap:
        breaches.append(f"Fairness parity gap {subgroup_parity_gap:.3f} > {max_parity_gap}")
    if psi_drift_score > max_psi:
        breaches.append(f"Distribution drift PSI {psi_drift_score:.3f} > {max_psi}")

    if breaches or base_mode == "HUMAN_IN_THE_LOOP":
        return GovernanceDecision(
            autonomy_mode="HUMAN_IN_THE_LOOP",
            escalate_to_human=True,
            reason="; ".join(breaches) if breaches else "High-impact domain requires mandatory human sign-off.",
        )

    return GovernanceDecision(
        autonomy_mode=base_mode,
        escalate_to_human=False,
        reason="All fairness, drift, and severity thresholds within bounds.",
    )


if __name__ == "__main__":
    scenarios: list[Dict[str, object]] = [
        {"use_case_severity": "low", "subgroup_parity_gap": 0.02, "psi_drift_score": 0.08},
        {"use_case_severity": "medium", "subgroup_parity_gap": 0.09, "psi_drift_score": 0.14},
        {"use_case_severity": "high", "subgroup_parity_gap": 0.01, "psi_drift_score": 0.05},
    ]

    for s in scenarios:
        decision = evaluate_responsible_ai_gate(**s)  # type: ignore[arg-type]
        print(f"Input {s} -> {decision}")

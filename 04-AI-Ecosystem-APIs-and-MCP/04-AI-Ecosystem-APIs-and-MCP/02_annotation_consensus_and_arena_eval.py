import math
from typing import List


def cohens_kappa(annotator_a: List[int], annotator_b: List[int]) -> float:
    """Computes Cohen's Kappa inter-annotator agreement for binary ground truth (Day 25)."""
    assert len(annotator_a) == len(annotator_b) and len(annotator_a) > 0
    n = len(annotator_a)
    agree = sum(1 for a, b in zip(annotator_a, annotator_b) if a == b)
    p_o = agree / n

    p_a1 = sum(annotator_a) / n
    p_b1 = sum(annotator_b) / n
    p_e = (p_a1 * p_b1) + ((1 - p_a1) * (1 - p_b1))

    if math.isclose(1.0 - p_e, 0.0):
        return 1.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def bradley_terry_win_prob(rating_a: float, rating_b: float) -> float:
    """Predicts pairwise arena preference probability P(Model A > Model B) (Day 25)."""
    prob = 1.0 / (1.0 + math.exp(rating_b - rating_a))
    return round(prob, 4)


if __name__ == "__main__":
    labels_1 = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1]
    labels_2 = [1, 0, 1, 0, 0, 1, 0, 0, 1, 1]
    kappa = cohens_kappa(labels_1, labels_2)
    print(f"Inter-Annotator Cohen's Kappa: {kappa} ({'Substantial Agreement' if kappa >= 0.61 else 'Needs Guideline Review'})")

    win_p = bradley_terry_win_prob(rating_a=1.45, rating_b=0.90)
    print(f"Bradley-Terry Pairwise Win Prob (Model A vs Model B): {win_p * 100:.2f}%")

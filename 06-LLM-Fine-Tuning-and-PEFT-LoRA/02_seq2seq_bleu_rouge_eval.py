import math
from collections import Counter
from typing import List


def compute_bleu_1_2(reference: str, candidate: str) -> float:
    """Computes brevity-penalized bigram BLEU score for seq2seq evaluation (Day 42)."""
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()
    if not cand_tokens:
        return 0.0

    precisions: List[float] = []
    for n in (1, 2):
        ref_ngrams = Counter(tuple(ref_tokens[i : i + n]) for i in range(max(0, len(ref_tokens) - n + 1)))
        cand_ngrams = Counter(tuple(cand_tokens[i : i + n]) for i in range(max(0, len(cand_tokens) - n + 1)))
        overlap = sum(min(count, ref_ngrams[ng]) for ng, count in cand_ngrams.items())
        total = max(1, sum(cand_ngrams.values()))
        precisions.append(max(overlap / total, 1e-9))

    geo_mean = math.exp(sum(math.log(p) for p in precisions) / len(precisions))
    bp = 1.0 if len(cand_tokens) > len(ref_tokens) else math.exp(1.0 - (len(ref_tokens) / len(cand_tokens)))
    return round(bp * geo_mean, 4)


def compute_rouge_l(reference: str, candidate: str) -> float:
    """Computes LCS-based ROUGE-L F1 score for structural recall (Day 42)."""
    ref = reference.lower().split()
    cand = candidate.lower().split()
    if not ref or not cand:
        return 0.0

    dp = [[0] * (len(cand) + 1) for _ in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        for j in range(1, len(cand) + 1):
            if ref[i - 1] == cand[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs = dp[-1][-1]
    prec = lcs / len(cand)
    rec = lcs / len(ref)
    if prec + rec == 0:
        return 0.0
    return round((2 * prec * rec) / (prec + rec), 4)


if __name__ == "__main__":
    ref_text = "LoRA freezes pretrained weights and trains compact low rank adapter matrices"
    cand_text = "LoRA freezes pretrained weights and trains low rank matrices"

    print("Reference :", ref_text)
    print("Candidate :", cand_text)
    print("BLEU-2    :", compute_bleu_1_2(ref_text, cand_text))
    print("ROUGE-L   :", compute_rouge_l(ref_text, cand_text))

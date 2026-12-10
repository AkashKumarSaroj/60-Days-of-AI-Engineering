from pathlib import Path
from typing import List, Set, Tuple


SAFE_WEIGHT_EXTENSIONS = {".safetensors", ".onnx", ".gguf"}
UNSAFE_PICKLE_EXTENSIONS = {".pt", ".pth", ".bin", ".pkl"}


def audit_model_artifact(filename: str) -> Tuple[bool, str]:
    """Blocks pickle-based model checkpoints prone to arbitrary code execution (Day 21)."""
    ext = Path(filename).suffix.lower()
    if ext in SAFE_WEIGHT_EXTENSIONS:
        return True, f"APPROVED: '{filename}' uses safe, zero-copy tensor serialization ({ext})."
    if ext in UNSAFE_PICKLE_EXTENSIONS:
        return False, f"REJECTED: '{filename}' uses pickle serialization ({ext}); convert to .safetensors."
    return False, f"UNKNOWN: Unrecognized artifact format '{ext}'."


def deduplicate_corpus(documents: List[str], jaccard_threshold: float = 0.75) -> List[str]:
    """Filters near-duplicate web-scraped training passages via token Jaccard similarity (Day 23)."""
    kept_docs: List[str] = []
    kept_shingles: List[Set[str]] = []

    for doc in documents:
        words = doc.lower().split()
        shingles = {" ".join(words[i : i + 3]) for i in range(max(1, len(words) - 2))}
        is_duplicate = False
        for existing in kept_shingles:
            union = len(shingles | existing) or 1
            sim = len(shingles & existing) / union
            if sim >= jaccard_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept_docs.append(doc)
            kept_shingles.append(shingles)

    return kept_docs


if __name__ == "__main__":
    for artifact in ("llama3_adapter.safetensors", "legacy_weights.bin", "model_checkpoint.pt"):
        _, msg = audit_model_artifact(artifact)
        print(msg)

    raw_corpus = [
        "Transformers replace sequential recurrence with parallel self-attention layers.",
        "Transformers replace sequential recurrence with parallel self-attention layers today.",
        "Safetensors prevent arbitrary code execution when loading pretrained weights.",
    ]
    clean = deduplicate_corpus(raw_corpus, jaccard_threshold=0.70)
    print(f"\nDeduplicated Corpus: {len(raw_corpus)} -> {len(clean)} unique documents")

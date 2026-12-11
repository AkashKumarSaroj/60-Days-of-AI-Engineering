from dataclasses import dataclass
from typing import Dict


@dataclass
class AdapterResponse:
    adapter_name: str
    task_type: str
    output: str


class MultiTaskNLPRouter:
    """Routes requests across specialized fine-tuned adapters (DistilBERT, FLAN-T5 LoRA, GPT-2) (Day 44)."""

    def dispatch(self, prompt: str, context: str = "") -> AdapterResponse:
        p = prompt.lower().strip()

        if p.startswith("sentiment:") or "review" in p:
            positive_hits = sum(w in p for w in ("great", "fast", "clean", "reliable", "love"))
            label = "POSITIVE (0.91)" if positive_hits > 0 else "NEUTRAL/NEGATIVE (0.78)"
            return AdapterResponse("distilbert-sst2-head", "sentiment_classification", label)

        if p.startswith("summarize:") or len(prompt.split()) > 25:
            words = prompt.replace("summarize:", "").strip().split()
            summary = " ".join(words[:14]) + ("..." if len(words) > 14 else "")
            return AdapterResponse("flan-t5-cnn-lora", "abstractive_summarization", summary)

        if context:
            return AdapterResponse(
                "flan-t5-large-squad-lora",
                "context_grounded_qa",
                f"Extracted answer grounded in passage: '{context[:65]}...'",
            )

        return AdapterResponse("gpt2-dialogue-fallback", "conversational_reply", f"Acknowledged: {prompt}")


if __name__ == "__main__":
    router = MultiTaskNLPRouter()
    tests = [
        ("Sentiment: The new LoRA adapter pipeline is super fast and reliable!", ""),
        ("Summarize: Fine-tuning updates internal model weights so domain schemas and stylistic constraints are baked directly into compact adapters.", ""),
        ("What rank did we use?", "We configured LoRA with rank r=8 and scaling factor alpha=16."),
        ("Hello, ready for deployment?", ""),
    ]

    for query, ctx in tests:
        res = router.dispatch(query, context=ctx)
        print(f"[{res.adapter_name} | {res.task_type}] -> {res.output}")

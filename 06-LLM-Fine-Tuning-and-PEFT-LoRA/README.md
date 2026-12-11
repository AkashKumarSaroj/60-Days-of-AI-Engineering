# Module 06: LLM Fine-Tuning, PEFT (LoRA / QLoRA) & Multi-Task NLP Orchestration

**Roadmap Coverage:** Days 39 – 45 (`#60DaysOfAIEngineering`)  
**Course Reference:** Fine-Tuning for LLMs: from Beginner to Advanced (Axel Sirota)  
**Core Stack:** Python, NumPy, LoRA Low-Rank Decomposition ($W_0 + \frac{\alpha}{r}BA$), BLEU/ROUGE Metrics, Multi-Task Routing

---

## Engineering Milestones Covered (Days 39–45)

| Day | Topic | Key Engineering Takeaways |
| :--- | :--- | :--- |
| **Days 39–40** | **Fine-Tuning Foundations & FLAN-T5 Topology** | When RAG ends and weight adaptation begins (custom schemas, tone, domain behavior), and Encoder-Decoder (FLAN-T5) vs. Causal Decoder architectures. |
| **Day 41** | **Prompt Patterns & In-Context Control** | Task prefixes (`summarize: `, `translate: `), Few-Shot structural conditioning, Cognitive Verifier, Question Refinement, and context-budget limits. |
| **Day 42** | **Transfer Learning & BLEU / ROUGE Evaluation** | Freezing shared transformer backbones (`lm_head`-only adaptation) to prevent catastrophic forgetting, evaluated with precision-focused BLEU and recall-focused ROUGE-L. |
| **Day 43** | **PEFT & Low-Rank Adaptation (LoRA)** | Freezing base weights $W_0 \in \mathbb{R}^{d \times k}$ and training low-rank matrices $B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}$ scaled by $\alpha/r$ to slash VRAM and produce hot-swappable adapters. |
| **Day 44** | **Multi-Task NLP Chatbot Architecture** | Routing incoming requests across specialized fine-tuned modules (DistilBERT sentiment, FLAN-T5+LoRA summarization & SQuAD Q&A, GPT-2 dialogue) behind a REST microservice. |
| **Day 45** | **LoRA (16-bit) vs. QLoRA (4-bit NF4) Benchmark** | Quantifying the ~60–70% base VRAM reduction from 4-bit NormalFloat quantization vs. ~15–25% dequantization compute overhead while preserving convergence quality. |

---

## Scripts in This Module

1. `01_lora_low_rank_adapter.py` — From-scratch NumPy implementation of LoRA weight injection ($W = W_0 + \frac{\alpha}{r}BA$), parameter-reduction audit, and FP16 LoRA vs. 4-bit QLoRA VRAM estimator (Days 43 & 45).
2. `02_seq2seq_bleu_rouge_eval.py` — Implements n-gram precision BLEU (with brevity penalty) and Longest Common Subsequence ROUGE-L for evaluating fine-tuned sequence-to-sequence outputs (Day 42).
3. `03_multitask_nlp_router.py` — Intent-driven multi-task NLP orchestrator routing requests across Sentiment Analysis, Abstractive Summarization, Context-Grounded Q&A, and Dialogue Fallback (Day 44).

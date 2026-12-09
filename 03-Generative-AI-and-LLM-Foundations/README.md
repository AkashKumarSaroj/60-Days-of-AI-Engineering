# Module 03: Generative AI, Deep Learning Dynamics & Transformer Foundations

**Roadmap Coverage:** Days 17 – 20 (`#60DaysOfAIEngineering`)  
**Course Reference:** Generative AI: Introduction to Large Language Models (LinkedIn Learning)  
**Core Stack:** Python, NumPy, Regex Guardrails, Autoregressive Sampling

---

## Engineering Milestones Covered (Days 17–20)

| Day | Topic | Key Engineering Takeaways |
| :--- | :--- | :--- |
| **Day 17** | **Generative AI & Foundation Models** | Discriminative $P(Y \mid X)$ vs. autoregressive generative $P(w_t \mid w_{<t})$ modeling, Neural Scaling Laws, emergent capabilities (ICL, CoT), and Base $\rightarrow$ Instruct (SFT) $\rightarrow$ Dialogue (RLHF/DPO) alignment stages. |
| **Day 18** | **Deep Learning & Training Dynamics** | Non-linear activation necessity (ReLU vs. linear collapse), Cross-Entropy / MSE loss formulation, chain-rule backpropagation, and architectural progression from MLPs/CNNs/RNNs to Transformers. |
| **Day 19** | **Transformer Self-Attention Mechanics** | Linear $Q, K, V$ projections, Scaled Dot-Product Attention $\text{softmax}((QK^T)/\sqrt{d_k})V$ variance stabilization, causal masking, and Multi-Head subspace specialization. |
| **Day 20** | **Production Bottlenecks & LLM Guardrails** | Mitigating hallucinations, adversarial prompt injections, and PII leakage using input sanitation, PII redaction, and strict schema validation. |

---

## Scripts in This Module

1. `01_autoregressive_and_mlp_backprop.py` — Demonstrates autoregressive temperature-controlled next-token generation $P(w_t \mid w_{<t})$ alongside a from-scratch NumPy 2-layer ReLU neural network trained via chain-rule backpropagation.
2. `02_multi_head_self_attention.py` — Implements Scaled Dot-Product Attention (with $\sqrt{d_k}$ variance scaling and causal masking) and Multi-Head Attention splitting across parallel representation subspaces.
3. `03_llm_production_guardrails.py` — Production defense pipeline enforcing prompt-injection blocking, regex PII redaction, and structured JSON output verification.

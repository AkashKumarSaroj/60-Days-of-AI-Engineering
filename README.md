# 60 Days of AI Engineering (`#60DaysOfAIEngineering`)

**Author:** Akash Kumar Saroj — BS in Computer Science & Data Analytics, **IIT Patna**  
**Focus:** End-to-End AI Engineering — Data Science, Predictive ML, Transformers, Vector Databases, Advanced RAG, PEFT/LoRA Fine-Tuning, Cloud GenAI, GenAIOps & Responsible AI

---

## Repository Architecture (8 End-to-End Modules)

| Module | Folder | Roadmap Days | Core Engineering Scope |
| :--- | :--- | :--- | :--- |
| **01** | [`01-Python-for-Data-Science-and-ML`](./01-Python-for-Data-Science-and-ML) | Days 1 – 12 | Vectorized NumPy broadcasting, Pandas wrangling, statistical EDA, and web scraping pipelines. |
| **02** | [`02-Predictive-ML-and-NLP-Pipelines`](./02-Predictive-ML-and-NLP-Pipelines) | Days 13 – 16 | Sample-adequacy & multicollinearity hygiene, Logistic Regression, K-Means vs. DBSCAN, PCA manifolds, Random Forest OOB, and NLP normalization. |
| **03** | [`03-Generative-AI-and-LLM-Foundations`](./03-Generative-AI-and-LLM-Foundations) | Days 17 – 20 | Autoregressive sampling $P(w_t \mid w_{<t})$, 2-layer ReLU backprop, Multi-Head Scaled Dot-Product Attention, and production LLM guardrails. |
| **04** | [`04-AI-Ecosystem-APIs-and-MCP`](./04-AI-Ecosystem-APIs-and-MCP) | Days 21 – 25 | `.safetensors` artifact security, corpus deduplication, Cohen's Kappa consensus, Bradley-Terry evals, and Model Context Protocol (MCP) JSON-RPC server. |
| **05** | [`05-Vector-Databases-and-Advanced-RAG`](./05-Vector-Databases-and-Advanced-RAG) | Days 26 – 38 | Cosine/L2/IP vector math, Semantic LLM Caching, Metadata + Hybrid BM25/Dense RRF search, query routing, and RAG Triad evaluation. |
| **06** | [`06-LLM-Fine-Tuning-and-PEFT-LoRA`](./06-LLM-Fine-Tuning-and-PEFT-LoRA) | Days 39 – 45 | Low-Rank Adaptation ($W_0 + \frac{\alpha}{r}BA$), FP16 LoRA vs. 4-bit QLoRA VRAM benchmarking, BLEU/ROUGE-L metrics, and Multi-Task NLP routing. |
| **07** | [`07-Cloud-GenAI-GenAIOps-and-Responsible-AI`](./07-Cloud-GenAI-GenAIOps-and-Responsible-AI) | Days 46 – 56 | SHA-256 Prompt Registry, step-level latency tracers, PII/injection shields, groundedness gates, and Responsible AI fairness/drift escalation gates. |
| **08** | [`08-Final-Capstone-SentinelRAG`](./08-Final-Capstone-SentinelRAG) | Days 57 – 60 | **SentinelRAG Capstone:** 4-layer production RAG agent combining thresholded retrieval, versioned routing, guardrails, and span telemetry. |

---

## Quickstart

```bash
git clone [https://github.com/AkashKumarSaroj/60-Days-of-AI-Engineering.git](https://github.com/AkashKumarSaroj/60-Days-of-AI-Engineering.git)
cd 60-Days-of-AI-Engineering
python 08-Final-Capstone-SentinelRAG/03_guardrails_and_telemetry.py 

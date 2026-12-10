# Module 05: Vector Databases, Semantic Caching & Advanced RAG Pipelines

**Roadmap Coverage:** Days 26 – 38 (`#60DaysOfAIEngineering`)  
**Course References:** Vector Databases for Caching & RAG (Kumaran Ponnambalam) + Advanced RAG (Pragmatic AI Labs)  
**Core Stack:** Python, NumPy, Cosine/L2/IP Metrics, Semantic Caching, Hybrid BM25 + Dense RRF, RAG Triad

---

## Engineering Milestones Covered (Days 26–38)

| Day | Topic | Key Engineering Takeaways |
| :--- | :--- | :--- |
| **Days 26–27** | **Vector Spaces & Milvus Architecture** | Cosine vs. L2 vs. Inner Product metrics, ANN indexing (HNSW vs. IVF), decoupled compute/storage, `.flush()` segment sealing, and scalar hybrid filtering. |
| **Days 28–29** | **Semantic LLM Caching & RAG Foundations** | Embedding user prompts for calibrated distance-threshold cache hits (>95% latency drop) and end-to-end grounded RAG synthesis. |
| **Days 30–32** | **When to RAG, Subword Tokenization & Pooling** | Decision matrix (Prompting vs. SFT vs. RAG), BPE/WordPiece subword boundaries, and Mean vs. `[CLS]` pooling into dense sentence vectors. |
| **Days 33–34** | **Structure-Aware Chunking & Metadata Enrichment** | Overlapping & header-aware chunking, prepending structural breadcrumbs at ingestion, scalar metadata filtering, and HyDE synthetic questions. |
| **Days 35–36** | **Hybrid Retrieval, Re-Ranking & Query Routing** | Fusing sparse BM25 + dense vector rankings via Reciprocal Rank Fusion (RRF), cross-encoder re-ranking, and multi-query decomposition/routing. |
| **Days 37–38** | **RAG Triad Evaluation & Agentic RAG Loops** | Quantifying Context Relevance, Groundedness (Faithfulness), and Answer Relevance, plus iterative self-correcting agentic retrieval loops. |

---

## Scripts in This Module

1. `01_vector_metrics_and_semantic_cache.py` — Compares Cosine, L2, and Inner Product similarity alongside a calibrated-threshold Semantic LLM Cache (Days 26–29).
2. `02_hybrid_rrf_and_metadata_rag.py` — Implements metadata-enriched chunking, scalar pre-filtering, and Reciprocal Rank Fusion (RRF) combining sparse keyword scores with dense vector similarity (Days 33–35).
3. `03_query_router_and_rag_triad_eval.py` — Routes queries across SQL/Vector/Direct paths and evaluates RAG outputs using the RAG Triad (Context Relevance, Groundedness, Answer Relevance) (Days 36–38).

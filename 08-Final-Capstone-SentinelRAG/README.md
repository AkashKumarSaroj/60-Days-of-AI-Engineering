# Module 08 (Capstone): SentinelRAG — Guardrailed & Observable Enterprise RAG Agent

**Roadmap Coverage:** Days 57 – 60 (`#60DaysOfAIEngineering` Grand Finale)  
**Core Stack:** Python, Overlapping Window Chunking, Cosine Threshold Retrieval, SHA-256 Prompt Registry, Deterministic Agentic Router, PII/Injection Guardrails, Groundedness Gate & Telemetry

---

## 4-Layer Production Architecture

1. **Layer 1 — Retrieval Engine (`01_retrieval_engine.py`, Day 57):**
   - Overlapping word-window document chunking so semantic context is never sliced mid-thought.
   - Minimum cosine similarity thresholding (`min_similarity`) to filter low-relevance noise before generation.
   - Chunk-level source metadata (`[doc_name#chunk_id]`) for verifiable citations.
2. **Layer 2 — Versioned Prompt Registry & Tool Router (`02_prompt_registry_and_router.py`, Day 58):**
   - Semantic prompt versioning (`v1.0`, `v1.1`) tracked via SHA-256 content hashes.
   - Deterministic intent routing across `policy_rag_search`, `sla_cost_calculator`, and `safe_abstain`.
3. **Layer 3 — Guardrails & Span Telemetry (`03_guardrails_and_telemetry.py`, Day 59):**
   - Pre-inference regex PII redaction (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`) and prompt-injection shield.
   - Post-inference lexical groundedness verification gate blocking hallucinated answers.
   - Millisecond span-level GenAIOps observability trace logs.
4. **Layer 4 — Unified End-to-End Orchestrator (`04_sentinel_rag_orchestrator.py`, Day 60):**
   - Wires all 4 layers into a single auditable pipeline tested across policy queries, SLA/token math, PII-heavy inputs, and adversarial prompt-injection attacks.

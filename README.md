# Autonomous Multi-Agent Clinical & Regulatory Triage Assistant with Verifiable Hybrid RAG

**Complex Engineering Problem (CEP) Project | Institute of Industrial Electronics Engineering (IIEE) | Course IE-473: Artificial Intelligence**

**Academic Level:** Undergraduate, 7th Semester | **Duration:** 2 Weeks | **Group Size:** 2-3 Students

---

## Project Overview

This project implements an **Autonomous Multi-Agent Clinical & Regulatory Triage Assistant with Verifiable Hybrid Retrieval-Augmented Generation (RAG)**. The system addresses the critical need in healthcare compliance and hospital pharmacy practice for cross-referencing dense, multi-modal documentation before approving new treatment protocols or drug-formulary updates.

### Core Engineering Challenge

Design, implement, and empirically evaluate an Agentic RAG system capable of:
- Autonomous query decomposition into atomic sub-queries
- Hybrid retrieval (dense semantic + sparse lexical/tabular)
- Iterative self-reflection (grading retrieved evidence and reformulating queries upon low confidence)
- Temporal conflict resolution (superseded policies, revoked information)
- Strict claim-level citation verification under strict latency and compute budgets

### Why Agentic RAG?

A standard single-pass RAG pipeline fails in this high-stakes environment due to three critical bottlenecks:

1. **Naive dense vector search** misses exact drug codes, dosage thresholds, and tabular contraindications
2. **Conflicting policies** across different publication dates cause hallucinated or outdated synthesis
3. **Single LLM call** cannot dynamically decompose multi-hop queries or self-correct when retrieved evidence is insufficient

---

## Four-Specialized Agent Architecture

The system implements an explicit **directed-graph workflow** using LangGraph comprising four specialized roles/nodes:

### Agent 1: Planner & Query Decomposer
- **Classifies** incoming queries (simple factual, multi-hop comparative, temporal policy, out-of-scope)
- **Identifies** simple factual questions, multi-hop comparative questions, temporal policy questions, and out-of-scope questions
- **Decomposes** complex queries into atomic sub-queries for routing to appropriate retrieval tools

### Agent 2: Tool-Use & Retrieval Router
- **Selects** hybrid document retrieval (dense semantic + sparse lexical/BM25)
- **Selects** structured SQL/Pandas lookup for dosage calculations and tabular contraindications
- **Executes** relevant tools and applies metadata date filters
- **Routes** individual sub-queries to the appropriate retrieval tools

### Agent 3: Relevance & Conflict Grader (Self-Reflection Node)
- **Evaluates** retrieved evidence sufficiency and detects missing evidence
- **Detects** contradictory documents and checks temporal validity
- **Triggers** query reformulation when evidence is missing, ambiguous, or contradictory (max_iterations = 3, preventing infinite loops)
- **Avoids** unsupported conclusions

### Agent 4: Grounded Synthesizer & Citation Verifier
- **Generates** grounded responses with inline chunk-level citations [DocID, Sec, Date]
- **Verifies** citations against source chunks
- **Checks** claim-level evidence support via entailment/faithfulness checks
- **Abstains** when evidence is insufficient: "Insufficient verified evidence."

---

## Hybrid Retrieval Methodology

### Dual-Index Architecture

The system combines two complementary retrieval approaches:

#### Dense Semantic Retrieval
- Uses **sentence-transformers** all-MiniLM-L6-v2 embeddings
- Builds a **FAISS** vector index for cosine similarity search
- Supports semantic search over chunked text with metadata filtering

#### Sparse Lexical Retrieval (BM25)
- Implements **BM25** with custom tokenization supporting:
  - Exact drug names (capitalized compounds like Warfarin, Aspirin)
  - Numerical thresholds (mg, g, mcg, kg, %)
  - Codes and keywords (ICD-10, CPT)
  - Tabular terminology from embedded tables
- Supports exact match retrieval that dense vectors miss

#### Reciprocal Rank Fusion (RRF)
- Combines dense and sparse retrieval results using: `score = Σ(1 / (k + rank_i))` with k = 60
- Configurable RRF weighting (alpha parameter) for convex combination with cross-encoder scores

#### Cross-Encoder Reranking
- Uses **cross-encoder/nli-deberta-v3-base** to rerank retrieved passages
- Selects the top-k most relevant evidence passages
- Tunable convex combination: `combined = α × rerank_score + (1-α) × initial_score`

#### Metadata Filtering
- Supports filtering by **effective date**, **publication date**, **document category**, and **authority level**
- Enables temporal policy queries with date-based constraints
- Excludes synthetic documents (transparently labeled per CEP requirements)

---

## Knowledge Corpus Construction

### Document Composition
- **55 authentic documents** including open-access clinical guidelines, FDA drug safety communications, pharmacokinetic tables, and regulatory advisories
- **5 clearly labeled synthetic hospital SOPs** (never misrepresented as authentic publications)
- All documents have preserved: source URLs, titles, publication dates, effective dates, authority levels, and unique document IDs

### Structure-Aware Ingestion
- **Layout-aware PDF parsing** preserving Markdown/HTML table structures and embedded numerical information
- **Multi-column PDF text** handled via ordered text positioning
- **Section headings** identified using regex patterns (Markdown `###` headings, all-caps header lines, "Section X:" / "Chapter X:" patterns)
- **Structure-aware chunking** respects section boundaries with 1000-token chunk size and 200-token overlap
- **Rich metadata** attached to every chunk: doc_id, title, publication_date, effective_date, authority_level, document_category, source_url, section_path, table indices, synthetic flag

### Intentional Conflict Injection
- **10 controlled temporal conflict document pairs** where newer regulatory updates modify or revoke older protocols
- Demonstrates how newer FDA safety communications revise dosage limits or protocols defined in older clinical guidelines or hospital SOPs
- Historical documents preserved for auditing purposes
- Synthetic SOPs clearly labeled and never misrepresented as authentic publications

---

## Temporal Conflict Resolution

The system implements a dedicated temporal reasoning module that:

1. **Compares publication dates** (when the document was published/released)
2. **Compares effective dates** (when the protocol or guidance takes effect)
3. **Identifies superseded policies** - newer authoritative guidance replacing older protocols
4. **Identifies explicitly revoked information** - e.g., FDA communications revoking previously listed contraindications
5. **Prefer**s applicable newer authoritative guidance while preserving historical information for auditing
6. **Explains** why a particular document was selected based on authority hierarchy and date comparison

### Resolution Rules (priority order):

1. **Newer authoritative guidance** supersedes older guidance when the newer document has equal or higher authority level
2. **Authority overrides date** - if the older document has higher authority level, it is preserved with the newer changes documented alongside
3. **Explicitly revoked information** is identified and flagged (e.g., FDA 2021 revoking a 2017 contraindication)
4. **Both preserved** for comparable authority and effective dates, with user presented both perspectives
5. **Historical documents always preserved** for auditing, regardless of newer guidance

### Example Conflict Scenarios

- **FDA 2018 Warfarin guideline** (max dosage 400mg) vs. **FDA 2023 Safety Communication** (max dosage 300mg): Newer guidance supersedes; 2018 guidance preserved for auditing
- **2017 FDA contraindication** (Drug X contraindicated for Condition Y) vs. **FDA 2021 Safety Communication** (contraindication revoked): Explicit revocation identified; current status: no contraindication

---

## Technology Stack

| Component | Technology |
|---|---|
| **Language** | Python 3.11 |
| **Framework** | LangGraph (directed-graph workflow) |
| **Embeddings** | sentence-transformers all-MiniLM-L6-v2 |
| **Vector Search** | FAISS (inner product search) |
| **Sparse Retrieval** | rank-bm25 (custom tokenization) |
| **Reranking** | cross-encoder/nli-deberta-v3-base |
| **Fusion** | Reciprocal Rank Fusion (RRF, k=60) |
| **PDF Processing** | pdfplumber (layout-aware extraction) |
| **LLM Runtime** | Ollama/vLLM (open-weights models) |
| **UI** | Streamlit |
| **Evaluation** | RAGAS, NLI entailment, custom metrics |
| **Packaging** | requirements.txt, Docker, docker-compose.yml |

### Compute & Cost Efficiency
- **Reproducible open-weights models** via Ollama/vLLM
- **Strict token budget** < 4,500 tokens per query average
- **Bounded reflection loops** (max_iterations = 3) preventing runaway execution
- **P95 latency targets**: < 12s multi-hop, < 4s single-hop

---

## Installation

### Prerequisites
- Python 3.11+
- Ollama installed and running (for open-weights LLM and embeddings)

### Step 1: Clone the Repository
```bash
git clone https://github.com/mustafakhan05/Autonomous-Multi-Agent-Clinical-Regulatory-Agentic-RAG.git
cd CEP
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Start Ollama
```bash
ollama serve
```

### Step 4: Pull Required Models
```bash
ollama pull nomic-embed-text
ollama pull mistral
```

### Step 4: Run the Project
```bash
# Option A: Streamlit UI
streamlit run app/streamlit_app.py

# Option B: Python workflow
python setup_project.py
```

### Step 5: Verify Installation
```bash
python tests/test_imports.py
```

---

## Project Structure

```
CEP/
├── CEP_AI_Agentic_RAG_Undergraduate.pdf  (original university PDF)
├── README.md  (this file)
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── setup_project.py
├── requirements.txt
├── .env.example
├── app/
│   └── streamlit_app.py
├── datasets/
│   └── golden_evaluation/
│       └── golden_dataset.py
├── figures/  (architecture diagrams and benchmark plots)
├── outputs/
│   └── traces/  (JSON execution traces)
├── report/
│   └── CEP_Technical_Report.docx
├── scripts/
├── src/
│   ├── ingestion/  (chunk_schema.py, pdf_extractor.py, ingestion.py)
│   ├── retrieval/  (dense_retriever.py, bm25_retriever.py, rrf_fusion.py, cross_encoder_reranker.py, metadata_filter.py)
│   ├── agents/  (planner.py, router.py, grader.py, synthesizer.py, workflow.py)
│   ├── temporal/  (conflict_pairs.py)
│   ├── evaluation/  (ablation_study.py)
│   ├── safety/
│   └── tracing/
├── datasets/golden_evaluation/golden_dataset.py
├── tests/
│   └── test_imports.py
└── diagrams/  (Mermaid diagrams - to be rendered)
```

---

## Evaluation Methodology

### Golden Evaluation Dataset
- **50 question-answer-evidence triplets** with exact stratified distribution:
  - 15 Single-hop factual questions (direct, single-document answers)
  - 15 Multi-hop cross-document synthesis questions (requiring integration from multiple documents)
  - 10 Temporal conflict resolution questions (testing policy supersession and revocation)
  - 10 Unanswerable/out-of-scope traps (testing abstention mechanism)

### Three Configurations (Ablation Study)

| Configuration | Description |
|---|---|
| **Naive Dense RAG** | Dense retrieval only, basic context construction, single-pass generation |
| **Hybrid RAG** | Dense retrieval + BM25 + RRF fusion + metadata filtering + cross-encoder reranking |
| **Full Agentic Hybrid RAG** | All above + four-agent architecture, query decomposition, tool routing, evidence grading, temporal conflict resolution, citation verification, abstention guardrails |

### University Target Metrics

| Metric | Target |
|---|---|
| Recall@5 | >= 0.85 |
| Faithfulness | >= 0.92 |
| Answer Correctness Improvement | >= 20% over Naive Baseline |
| P95 Multi-Hop Latency | < 12 seconds |
| P95 Single-Hop Latency | < 4 seconds |
| Average Tokens per Query | < 4,500 |
| Abstention Accuracy (unanswerable/OOS) | >= 90% |

### Metrics Calculated
- **Retrieval Quality**: Recall@5, MRR, nDCG@5
- **Generation Quality**: RAGAS Faithfulness/NLI entailment, Answer Correctness (EM + LLM-judge), Exact Match for structured table answers
- **Operational Efficiency**: P50/P95 latency, tokens per query, agent iteration count
- **Error Taxonomy**: Classification of failure modes (retrieval, generation, temporal conflict, abstention, latency)

---

## Limitations

1. **Model Dependency**: Performance depends on open-weights model capabilities (embedding model, cross-encoder, LLM)
2. **Corpus Coverage**: System knowledge limited to 55 authentic documents + 5 labeled synthetic documents
3. **Temporal Scope**: Conflict resolution limited to document pairs in the corpus
4. **Query Complexity**: Designed for specified query types (simple factual, multi-hop, temporal, out-of-scope)
5. **Abstention Accuracy**: >= 90% target measured against curated golden evaluation dataset
6. **Clinical Disclaimer**: Academic research prototype, not a real clinical decision-support or medical-advice product
7. **Token Budget**: 4,500 token per query average may be exceeded for complex multi-hop queries
8. **Offline Operation**: Requires full corpus and indices available locally

### Future Work
- Expand corpus with additional clinical guidelines and FDA communications
- Optimize agent workflow for reduced latency
- Explore more efficient reranking strategies
- Evaluate system with healthcare professionals for clinical usefulness assessment

---

## Screenshots and Diagrams

![System Architecture](diagrams/architecture_diagram.png)

![Four-Agent Workflow](diagrams/agent_workflow.png)

![Hybrid Retrieval Pipeline](diagrams/hybrid_retrieval_pipeline.png)

![Temporal Conflict Resolution](diagrams/temporal_conflict.png)

![End-to-End Execution Flow](diagrams/execution_flow.png)

*Note: Diagrams are generated using Mermaid.js and rendered to PNG. See the diagrams/ directory for the source Mermaid files.*

---

## References

[1] Lewis, M., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS.
[2] Yao, S., et al. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. arXiv:2210.03629.
[3] Yao, S., et al. (2023). Cross-encoder/nli-deberta-v3-base for Reranking. HuggingFace.
[4] LangChain (2024). LangGraph: Stateful Multi-Agent Reasoning.
[5] Gao, L., et al. (2023). Retrieval-Augmented Generation for Large Language Models: A Survey. arXiv:2310.17927.
[6] Wang, B., et al. (2023). RAGAS: A Framework for RAG Evaluation. arXiv:2308.03850.
[7] Jiang, H., et al. (2022). Temporal Reasoning in Patent Retrieval with RAG. ACM SIGIR.
[8] FDA Drug Safety Communications. Various dates.
[9] Clinical Practice Guidelines. Various authoritative sources.

---

## Contact

**Institute:** Institute of Industrial Electronics Engineering (IIEE)  
**Course:** IE-473: Artificial Intelligence (Undergraduate, 7th Semester)  
**Project:** Complex Engineering Problem (CEP) - Autonomous Multi-Agent Clinical & Regulatory Triage Assistant with Verifiable Hybrid RAG

*This project is an academic research prototype, not a real clinical decision-support or medical-advice product. All outputs should be verified by qualified healthcare professionals.*
# RAG Pipeline — LangChain + FAISS

A production-style Retrieval Augmented Generation (RAG) pipeline using LangChain, FAISS vector search, and a local open-source LLM (Flan-T5). Built on a combined healthcare and financial domain knowledge base — no OpenAI API key required.

---

## Project Structure

```
2_rag_pipeline/
├── rag_pipeline.py      # Core RAG pipeline: ingest, embed, retrieve, generate
├── evaluate.py          # Evaluation using semantic similarity scoring
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Architecture

```
Documents
    │
    ▼
Text Splitter (RecursiveCharacterTextSplitter)
    │
    ▼
Embeddings (sentence-transformers/all-MiniLM-L6-v2)
    │
    ▼
FAISS Vector Index  ◄──── saved to disk
    │
    ▼
Retriever (top-k=3 similarity search)
    │
    ▼
Prompt Template + Context
    │
    ▼
LLM (google/flan-t5-base — local, no API key)
    │
    ▼
Answer + Source Documents
```

---

## Knowledge Base

12 documents across two domains:

**Healthcare**
- Hypertension diagnosis and treatment
- Type 2 diabetes mellitus
- Cardiovascular risk assessment (Framingham Score)
- BMI classification
- Chronic kidney disease staging
- Cholesterol management guidelines

**Finance / Credit Risk**
- Credit risk metrics (PD, LGD, EAD)
- FICO score ranges
- Debt-to-income ratio guidelines
- Dodd-Frank Act overview
- Value at Risk (VaR)
- Anti-money laundering (AML) indicators

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/yourusername/rag-pipeline-faiss.git
cd rag-pipeline-faiss
pip install -r requirements.txt

# 2. Build vectorstore and run queries
python rag_pipeline.py

# 3. Evaluate pipeline quality
python evaluate.py
```

---

## Evaluation

The `evaluate.py` script runs 5 ground-truth QA pairs and scores answers using semantic similarity (cosine similarity via sentence-transformers).

| Metric | Description |
|---|---|
| Pass Rate | % of answers with similarity > 0.5 |
| Avg Semantic Similarity | Mean cosine similarity across all QA pairs |

Results saved to `reports/evaluation_report.json`.

---

## Key Concepts Demonstrated

- **Document chunking** — RecursiveCharacterTextSplitter with overlap
- **Dense retrieval** — FAISS flat index with cosine similarity
- **Prompt engineering** — custom prompt template with context injection
- **Local LLM inference** — Flan-T5 via HuggingFace pipeline, no API cost
- **RAG evaluation** — semantic similarity scoring against ground truth
- **Persistent vectorstore** — FAISS index saved and reloaded from disk

---

## Tech Stack

- Python 3.10+
- LangChain 0.1
- FAISS (CPU)
- sentence-transformers
- Hugging Face Transformers
- Flan-T5-base (local, open-source)

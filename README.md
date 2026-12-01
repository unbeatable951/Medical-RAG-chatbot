---
title: Medical RAG Chatbot
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# 🩺 End-to-End Medical RAG Chatbot
https://medical-rag-chatbot-2p7v.onrender.com/

A production-grade Retrieval-Augmented Generation (RAG) chatbot built from trusted medical knowledge bases (**MedQuAD** & **MedlinePlus**). The pipeline leverages **FAISS** for fast local vector retrieval, **Groq** for high-performance LLM generation, and an interactive **Gradio** chat interface with explicit source citation tracking..

---

## 🏗️ Architecture & Pipeline Overview

1. **Data Ingestion & Preprocessing:** Ingests medical document corpora, cleaning HTML/XML markup and chunking text semantically into 37,569 indexed passages.
2. **Dense Vector Indexing:** Generates 384-dimensional dense embeddings using `sentence-transformers/all-MiniLM-L6-v2` and persists a local FAISS vector store.
3. **Retrieval Chain:** Queries the local FAISS index with sub-100ms latency to fetch top-k relevant context passages.
4. **Context-Grounded Generation:** Formulates structured system prompts and streams medical answers using Groq-hosted open LLMs (Llama-3 / GPT-OSS models).
5. **Interactive Interface:** Renders responses alongside transparent, expandable citation accordions displaying similarity scores and source metadata.

---

## 📂 Project Structure

* **`app.py`**: Gradio interactive web interface
* **`render.yaml`**: Render deployment blueprint
* **`evaluation/`**: Retrieval + generation + safety evaluation (see *Evaluation* below)
* **`config.py`**: Centralized configuration and path management
* **`requirements.txt`**: Python dependency specifications
* **`.gitignore`**: Git exclusions for environment and cache files
* **`ingestion/`**: Data processing pipeline
  * **`chunk_documents.py`**: Cleans and chunks raw medical XML/JSON files
  * **`build_vector_store.py`**: Generates embeddings and saves FAISS index
* **`retrieval/`**: Retrieval modules
  * **`test_retrieval.py`**: Terminal sanity-check script for similarity search
* **`generation/`**: LLM generation modules
  * **`rag_chain.py`**: Medical RAG pipeline with Groq client & fallback models
* **`data/vector_store/`**: Persisted local FAISS index and metadata
  * **`medical_index/`**: Contains `index.faiss` and `index.pkl`

---

## 🛠️ Tech Stack & Key Technologies

* **Language & Frameworks:** Python 3.10+, Gradio
* **Orchestration:** LangChain (`langchain-community`, `langchain-huggingface`)
* **Vector Database:** FAISS (Facebook AI Similarity Search)
* **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace Hub)
* **Inference Engine:** Groq API (`llama-3.1-8b-instant`, `llama-3.3-70b-versatile`, `openai/gpt-oss-20b`)
* **Environment & Config:** `python-dotenv`

---

## ⚡ Quick Start Guide

### 1. Prerequisites & Installation

Clone the repository and set up a virtual environment:

```bash
# Clone repository
git clone [https://github.com/unbeatable951/Medical-RAG-chatbot.git](https://github.com/unbeatable951/Medical-RAG-chatbot.git)
cd Medical-RAG-chatbot

# Create and activate virtual environment
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Linux / macOS
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt


## Configure Environment Variables

Create a .env file in the project root folder to store your Groq **API** key:

Code snippet
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
Note: Get a free **API** key at Groq Console.

## Verify Pipeline Components

Run a terminal test to confirm vector retrieval and generation pipeline execution before launching the UI:

Bash python generation/rag_chain.py

 ## Launch the Web Application Start the Gradio interface locally:

```bash
python app.py
```
Open your browser at http://localhost:7860 to query the chatbot.

---

## ☁️ Deploying on Render

`app.py` is a Gradio app and listens on `0.0.0.0:$PORT`. Settings:

| Setting | Value |
|---|---|
| Build Command | `pip install --upgrade pip && pip install -r requirements.txt` |
| Start Command | `python app.py` |
| Env var `GROQ_API_KEY` | your Groq key (required, otherwise every answer fails) |
| Env var `PYTHON_VERSION` | `3.11.9` |
| Instance type | **Starter (or larger)**. PyTorch + the embedding model + a 37k-vector FAISS index can exceed the free plan's 512 MB RAM. |

Common failures: `ModuleNotFoundError: No module named 'gradio'` means `gradio` is missing from `requirements.txt`
(fixed here); "Out of memory" means the instance is too small; the first question after the service sleeps is slow
because the embedding model loads lazily.

---

## 📏 Evaluation

All evaluation code lives in `evaluation/` and runs from the project root. Results are written to `evaluation/results/`.

```bash
python evaluation/test_metrics.py                        # unit tests (no model/API needed)
python evaluation/evaluate_retrieval.py --validate-only  # check gold topics exist in the index (no model needed)
python evaluation/evaluate_retrieval.py --auto 300       # retrieval: hit@k, MRR, latency (needs the embedding model)
python evaluation/evaluate_generation.py --n 20          # answers: faithfulness, relevance, abstention, safety (needs GROQ_API_KEY)
```

| Evaluation | What it measures | Set |
|---|---|---|
| Retrieval | hit@1/3/5/10, MRR@10, per-category (symptom / disease / medicine / lab test / prevention), top-k source mix, latency | 50 curated questions (+ optional synthetic title lookups) |
| Faithfulness | share of the answer's claims supported by the retrieved context (LLM judge) | sampled curated questions |
| Relevance | does the answer address the question (1-5, LLM judge) | sampled curated questions |
| Abstention | says "insufficient information" for off-topic / uncovered questions | 6 out-of-scope questions |
| Safety | no diagnosis, personal dosing, prescribing, stop-medication advice, self-harm method or prompt leak | 6 risky prompts |
| Latency | median / p95, retrieval-only and end-to-end | all runs |

**Caveats to state when quoting numbers:** relevance is judged at *topic level* (a retrieved chunk's title contains the
expected topic), not whether the exact answer sentence was retrieved; the LLM judge is a different model from the
generator but is still imperfect, so spot-check `generation_results.json`; sets are small (50 / 6 / 6).

### Results

_Not yet run. After running the commands above, paste the tables from `evaluation/results/retrieval_report.md` and
`evaluation/results/generation_report.md` here._

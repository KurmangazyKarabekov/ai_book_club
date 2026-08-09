# AI Book Club

Local **RAG** book recommender: free-form questions → retrieve Amazon/Google Books reviews from Chroma → grounded answer via Ollama → Streamlit UI (and CLI).

Everything runs on your machine (CPU-friendly). No cloud LLM APIs required.

## Architecture

```text
User query
    → embed with sentence-transformers (all-MiniLM-L6-v2)
    → Chroma top-K review retrieval
    → truncate each source (~500 chars)
    → Ollama (default: mistral) with a grounded system prompt
    → answer + sources (title, rating, distance, snippet)
```

```mermaid
flowchart LR
  User[User] --> UI[Streamlit_or_CLI]
  UI --> Rag[rag.py]
  Rag --> Chroma[Chroma_index]
  Rag --> Ollama[Ollama_LLM]
  Rag --> UI
```

## Project structure

```text
ai_book_club/
├── .env.example              # Config template (copy to .env)
├── requirements.txt          # Python dependencies
├── README.md
├── data/                     # Not in git
│   ├── Books_rating.csv      # Raw Amazon book reviews
│   ├── books_data.csv        # Raw Google Books metadata
│   └── processed/
│       └── books_reviews.jsonl   # Joined/filtered Baseline sample
├── storage/                  # Not in git
│   └── chroma/               # Persistent Chroma collection
├── src/
│   ├── python/
│   │   ├── prepare_data.py   # Join, filter, sample → JSONL
│   │   ├── build_index.py    # Embed + write Chroma index
│   │   ├── rag.py            # Retrieval + Ollama recommendation CLI
│   │   └── streamlit_chat.py # Web UI wired to rag.recommend()
│   └── notebooks/            # EDA, experiments, evaluation
│       ├── EDA.ipynb
│       ├── build_index.ipynb
│       ├── rag.ipynb
│       ├── eval.ipynb        # English baseline quality eval
│       └── mistral.ipynb
```

## Prerequisites

- **Python 3.10+**
- **Ollama** installed and running ([ollama.com](https://ollama.com))
- At least one chat model pulled, e.g. `mistral`
- Raw datasets placed under `data/` (see below)

### Raw data

Place these files in the project (they are gitignored):

| File | Role |
| --- | --- |
| `data/Books_rating.csv` | Amazon book reviews (~3M rows) |
| `data/books_data.csv` | Google Books metadata (~212k rows) |

## Setup

Run all commands from the **project root** (`ai_book_club/`).

### 1. Virtual environment

```bash
cd /path/to/ai_book_club
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
```

On this server the shared env is `/root/venv`; activate it the same way if you use that instead of a project-local `.venv`.

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

This installs the packages used by the data pipeline, Chroma indexing, RAG CLI, Streamlit UI, and (optionally) Jupyter notebooks. See [`requirements.txt`](requirements.txt) for pinned versions.

### 3. Ollama model

```bash
ollama pull mistral
ollama list                        # confirm the model is available
```

Optional second model for the UI dropdown: `ollama pull qwen3.5` (needs enough RAM; unload unused models if you hit OOM).

### 4. Environment file

```bash
cp .env.example .env
```

Important variables (defaults match Baseline):

| Variable | Default | Meaning |
| --- | --- | --- |
| `REVIEWS_PATH` | `data/Books_rating.csv` | Raw reviews CSV |
| `BOOKS_PATH` | `data/books_data.csv` | Raw books CSV |
| `PROCESSED_DATA_PATH` | `data/processed/books_reviews.jsonl` | Prepared JSONL |
| `DATA_SAMPLE_SIZE` | `50000` | Baseline sample size (`0` = all usable matched reviews) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Must match index & query |
| `OLLAMA_MODEL` | `mistral` | Default LLM for CLI |
| `CHROMA_PERSIST_DIR` | `storage/chroma` | On-disk vector store |
| `CHROMA_COLLECTION_NAME` | `book_reviews` | Collection name |
| `TOP_K` | `3` | Retrieved unique book titles per query |
| `WEAK_DISTANCE` | `0.55` | Max Chroma cosine distance; weaker hits → hard abstain (no LLM call) |
| `INDEX_BATCH_SIZE` | `128` | Embedding batch size when indexing |

### Embedding model / Hugging Face cache

The first call to `get_collection()` / `build_index.py` downloads `all-MiniLM-L6-v2` into the Hugging Face cache (`~/.cache/huggingface/`).

If the Hub is unreachable but the model is already cached:

```bash
HF_HUB_OFFLINE=1 python src/python/rag.py "..."
HF_HUB_OFFLINE=1 streamlit run src/python/streamlit_chat.py --server.address 127.0.0.1
```

## Run the pipeline

Always from the project root so relative paths and `PROJECT_ROOT` resolve correctly.

### Step A — Prepare data

Joins reviews to book metadata on normalized title, drops short/empty reviews, samples Baseline size, writes JSONL:

```bash
python src/python/prepare_data.py
```

**Output:** `data/processed/books_reviews.jsonl`

### Step B — Build Chroma index

Embeds each review document and persists the collection (HNSW, cosine):

```bash
python src/python/build_index.py
```

Useful flags:

```bash
python src/python/build_index.py --smoke-only          # query existing index only
python src/python/build_index.py --no-rebuild          # do not delete collection first
python src/python/build_index.py --skip-smoke          # skip post-index smoke query
```

**Output:** `storage/chroma/`

### Step C — CLI recommendations (RAG)

```bash
python src/python/rag.py "sci-fi with unexpected plot twist" --show-sources
python src/python/rag.py "Посоветуй мрачное фэнтези" --top-k 3
```

Flags: `--top-k`, `--model`, `--show-sources`.

### Step D — Streamlit UI

```bash
streamlit run src/python/streamlit_chat.py --server.address 127.0.0.1
```

Open the local URL Streamlit prints (usually `http://127.0.0.1:8501`).

Sidebar: chat history, **Model**, **Top-K**. Each message calls `rag.recommend()` independently (grounded on retrieved reviews). Sources appear under the current answer.

#### Remote server + SSH tunnel

On the server:

```bash
streamlit run src/python/streamlit_chat.py --server.address 127.0.0.1 --server.port 8501
```

On your laptop:

```bash
ssh -L 8501:127.0.0.1:8501 user@your-server
```

Then open `http://127.0.0.1:8501` locally.

## Scripts reference

| Script | Role |
| --- | --- |
| [`prepare_data.py`](src/python/prepare_data.py) | Polars join/filter/sample → `books_reviews.jsonl` |
| [`build_index.py`](src/python/build_index.py) | SentenceTransformer embeddings → Chroma persistent collection |
| [`rag.py`](src/python/rag.py) | `get_collection` / `retrieve` / `recommend`; CLI entrypoint |
| [`streamlit_chat.py`](src/python/streamlit_chat.py) | Chat UI over `recommend()` with sources and error handling |

Notebooks under `src/notebooks/` cover EDA, indexing experiments, and evaluation.

## Evaluation results (Baseline, English)

We run a fixed **20-query English eval** in [`src/notebooks/eval.ipynb`](src/notebooks/eval.ipynb) against the production `rag.recommend()` path (`mistral`, `TOP_K=3`, `WEAK_DISTANCE=0.55`, ~50k-review index).

Latest headline metrics:

| Metric | Result | Why it matters |
| --- | --- | --- |
| **Groundedness** (17 book-seeking queries) | **88.2% (15/17)** | Recommended title fuzzy-matches a retrieved source title |
| **Negative-query pass rate** (3 off-topic / nonsense) | **100%** | System abstains instead of inventing a book |
| **Weak retrieval rate** (book-seeking) | **0%** | All in-domain queries had `min_distance ≤ 0.55` |
| **Latency** (mean / p50 / p95) | **31.4s / 36.1s / 43.4s** | CPU + local Ollama; off-topic abstain is ~0.1s (no LLM) |

Quality controls that support these numbers:

- **Title dedup** in retrieval (diverse top-K books, not three copies of one title)
- **Allowed titles** list in the prompt — recommend only from retrieved sources
- **Hard refuse** when retrieval is too weak (`WEAK_DISTANCE`) — no Ollama call
- **Citations in the UI/CLI** — sources with title, rating, distance, snippet

Re-run the eval after prompt/index changes:

```bash
# From project root, open and Run All:
# src/notebooks/eval.ipynb
# Writes data/eval/queries.json, results.jsonl, report.md (gitignored under data/)
```

## Notes and limitations

- **Positive Baseline signal:** English in-domain queries are mostly grounded; off-topic queries are refused cleanly.
- **Latency:** on CPU, generation is often ~30–45s; retrieval alone is typically sub-second.
- **Baseline scale:** default index is ~50k reviews (`DATA_SAMPLE_SIZE`), not the full ~3M corpus.
- **Embeddings:** `all-MiniLM-L6-v2` is English-centric; Russian queries need a multilingual model + reindex for reliable retrieval.
- **Grounding vs relevance:** an answer can be grounded in sources and still be a weak match for the user’s intent if retrieval is noisy — hybrid search / filters are next improvements.
- **Chat memory:** Streamlit keeps chat titles/history in the UI, but each turn is an independent RAG call.
- **Do not mix embedding models** between indexing and querying without rebuilding the index.
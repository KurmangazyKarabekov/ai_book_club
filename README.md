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
│   └── notebooks/            # EDA and experiments (optional)
│       ├── EDA.ipynb
│       ├── build_index.ipynb
│       ├── rag.ipynb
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
| `TOP_K` | `3` | Retrieved reviews per query |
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

Notebooks under `src/notebooks/` mirror experiments (EDA, index, RAG) and are optional for day-to-day use.

## Notes and limitations

- **Latency:** on CPU, generation often takes ~30–60+ seconds; retrieval itself is typically sub-second.
- **Baseline scale:** default index is ~50k reviews (`DATA_SAMPLE_SIZE`), not the full ~3M corpus.
- **Embeddings:** `all-MiniLM-L6-v2` is English-centric; Russian queries may retrieve poorly until a multilingual model + reindex.
- **Grounding:** the LLM is instructed to use only retrieved review context; weak/unrelated hits can still produce weak answers.
- **Chat memory:** Streamlit keeps chat titles/history in the UI, but each turn is an independent RAG call (no multi-turn dialogue context in the LLM).
- **Do not mix embedding models** between indexing and querying without rebuilding the index.

## License / data

Dataset files are not redistributed in this repository. Obtain Amazon Reviews / Google Books CSVs yourself and place them under `data/` as described above.

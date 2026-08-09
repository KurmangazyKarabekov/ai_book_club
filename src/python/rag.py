#!/usr/bin/env python3
"""RAG book recommendations: Chroma retrieval + Ollama generation."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv
from ollama import chat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_CHROMA_DIR = PROJECT_ROOT / "storage" / "chroma"
DEFAULT_COLLECTION = "book_reviews"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OLLAMA_MODEL = "mistral"
DEFAULT_TOP_K = 3
DEFAULT_MAX_CHARS = 500
DEFAULT_WEAK_DISTANCE = 0.55

WEAK_RETRIEVAL_ANSWER = """No suitable book in the retrieved reviews.
Reason:
- The closest reviews in the index are not similar enough to the question (weak retrieval).
- No recommendation is made to avoid inventing titles outside the retrieved context.
"""

SYSTEM_PROMPT = """You are a book recommendation assistant.
Recommend books ONLY using the provided review context.
You may ONLY recommend a book title that appears in the Allowed titles list / Source Title fields.
Do NOT invent book titles, authors, or facts from prior knowledge.
Do NOT recommend famous classics unless that exact title is in the retrieved sources.
If none of the retrieved sources fit the user question, do NOT invent an alternative.
Answer in the same language as the user question.

If a suitable source title exists, use this format:

Recommendation: <exact title from Allowed titles>

Why it fits:
- <reason 1 grounded in the sources>
- <reason 2 grounded in the sources>
- <reason 3 grounded in the sources>

Based on reviews:
- <short evidence from context>

Limitations:
- <what you could not confirm from the context>

If no source fits, use EXACTLY this format (and nothing else):

No suitable book in the retrieved reviews.
Reason:
- <why the retrieved reviews do not answer the question>
"""


def _path_from_env(key: str, default: Path) -> Path:
    value = os.getenv(key)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _str_from_env(key: str, default: str) -> str:
    return os.getenv(key, default)


def _int_from_env(key: str, default: int) -> int:
    raw = os.getenv(key)
    return int(raw) if raw is not None else default


def _float_from_env(key: str, default: float) -> float:
    raw = os.getenv(key)
    return float(raw) if raw is not None else default


def _normalize_title_key(title: str | None, index: int) -> str:
    if not title or not str(title).strip():
        return f"__empty_{index}"
    key = str(title).lower().strip()
    key = re.sub(r"\s+", " ", key)
    return key or f"__empty_{index}"


def get_collection(
    chroma_dir: Path | None = None,
    collection_name: str | None = None,
    embedding_model: str | None = None,
) -> Collection:
    chroma_dir = chroma_dir or _path_from_env("CHROMA_PERSIST_DIR", DEFAULT_CHROMA_DIR)
    collection_name = collection_name or _str_from_env(
        "CHROMA_COLLECTION_NAME", DEFAULT_COLLECTION
    )
    embedding_model = embedding_model or _str_from_env(
        "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
    )

    if not chroma_dir.exists():
        raise FileNotFoundError(f"Chroma directory not found: {chroma_dir}")

    embed_fn = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_collection(name=collection_name, embedding_function=embed_fn)


def retrieve(
    collection: Collection,
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    try:
        total = int(collection.count())
    except Exception:
        total = top_k
    n_results = max(top_k, min(top_k * 5, total if total > 0 else top_k))

    result = collection.query(query_texts=[query], n_results=n_results)
    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[None] * len(docs)])[0]

    hits: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
        meta = meta or {}
        title = meta.get("title")
        key = _normalize_title_key(title if isinstance(title, str) else None, i)
        if key in seen:
            continue
        seen.add(key)
        hits.append(
            {
                "title": title,
                "authors": meta.get("authors"),
                "rating": meta.get("rating"),
                "categories": meta.get("categories"),
                "distance": dist,
                "text": doc,
            }
        )
        if len(hits) >= top_k:
            break
    return hits


def build_context(hits: list[dict[str, Any]], max_chars: int = DEFAULT_MAX_CHARS) -> str:
    blocks: list[str] = []
    for i, hit in enumerate(hits, 1):
        text = (hit.get("text") or "")[:max_chars]
        blocks.append(
            f"[Source {i}] Title: {hit.get('title')} | "
            f"rating={hit.get('rating')} | authors={hit.get('authors')}\n"
            f"{text}"
        )
    allowed = " | ".join(str(h.get("title") or "").strip() or "(untitled)" for h in hits)
    blocks.append(f"Allowed titles: {allowed}")
    return "\n\n".join(blocks)


def build_messages(user_query: str, context: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"User question:\n{user_query}\n\n"
                f"Retrieved review context:\n{context}"
            ),
        },
    ]


def recommend(
    query: str,
    *,
    collection: Collection | None = None,
    top_k: int | None = None,
    ollama_model: str | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
    weak_distance: float | None = None,
) -> dict[str, Any]:
    top_k = top_k if top_k is not None else _int_from_env("TOP_K", DEFAULT_TOP_K)
    ollama_model = ollama_model or _str_from_env("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    weak_distance = (
        weak_distance
        if weak_distance is not None
        else _float_from_env("WEAK_DISTANCE", DEFAULT_WEAK_DISTANCE)
    )
    collection = collection or get_collection()

    sources = retrieve(collection, query, top_k=top_k)
    if not sources:
        return {
            "answer": "No relevant reviews found in the index.",
            "sources": [],
        }

    distances = [
        s["distance"] for s in sources if isinstance(s.get("distance"), (int, float))
    ]
    if distances and min(distances) > weak_distance:
        return {
            "answer": WEAK_RETRIEVAL_ANSWER,
            "sources": sources,
        }

    context = build_context(sources, max_chars=max_chars)
    messages = build_messages(query, context)
    response = chat(
        model=ollama_model,
        messages=messages,
        options={
            "num_predict": 180,
            "temperature": 0.3,
            "num_ctx": 2048,
        },
    )
    return {
        "answer": response.message.content or "",
        "sources": sources,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG book recommendations via Chroma + Ollama",
    )
    parser.add_argument("query", help="User question about books")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help=f"Number of retrieved reviews (default from env or {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Ollama model name (default from env or mistral)",
    )
    parser.add_argument(
        "--show-sources",
        action="store_true",
        help="Print retrieved sources after the answer",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    top_k = args.top_k if args.top_k is not None else _int_from_env("TOP_K", DEFAULT_TOP_K)
    ollama_model = args.model or _str_from_env("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)

    print("=== rag.py ===")
    print(f"model:  {ollama_model}")
    print(f"top_k:  {top_k}")
    print(f"query:  {args.query}")
    print()

    result = recommend(
        args.query,
        top_k=top_k,
        ollama_model=ollama_model,
    )
    print(result["answer"])

    if args.show_sources:
        print("\n=== sources ===")
        for i, src in enumerate(result["sources"], 1):
            snippet = (src.get("text") or "")[:200]
            print(
                f"#{i} | {src.get('title')} | rating={src.get('rating')} "
                f"| dist={src.get('distance')}"
            )
            print(snippet, "...\n")


if __name__ == "__main__":
    main()

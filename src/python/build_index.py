#!/usr/bin/env python3
"""Build Chroma vector index from processed book reviews JSONL."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_JSONL = PROJECT_ROOT / "data" / "processed" / "books_reviews.jsonl"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "storage" / "chroma"
DEFAULT_COLLECTION = "book_reviews"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 128
DEFAULT_TOP_K = 5
DEFAULT_SMOKE_QUERY = "sci-fi with unexpected plot twist"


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


def row_to_text(row: dict[str, Any]) -> str:
    return (
        f"Title: {row.get('title') or ''}\n"
        f"Authors: {row.get('authors') or ''}\n"
        f"Categories: {row.get('categories') or ''}\n"
        f"Description: {row.get('description') or ''}\n"
        f"Review: {row.get('review_text') or ''}"
    )


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def meta_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def build_collection(
    client: chromadb.PersistentClient,
    embed_fn: SentenceTransformerEmbeddingFunction,
    name: str,
    rebuild: bool = True,
) -> Collection:
    if rebuild:
        try:
            client.delete_collection(name)
        except Exception:
            pass
        return client.create_collection(
            name=name,
            embedding_function=embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    try:
        return client.get_collection(name=name, embedding_function=embed_fn)
    except Exception:
        return client.create_collection(
            name=name,
            embedding_function=embed_fn,
            metadata={"hnsw:space": "cosine"},
        )


def index_rows(
    collection: Collection,
    rows: list[dict[str, Any]],
    batch_size: int,
) -> int:
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for i, row in enumerate(tqdm(rows, desc="Prepare documents")):
        ids.append(f"doc_{i}")
        documents.append(row_to_text(row))
        metadatas.append(
            {
                "book_id": meta_str(row.get("book_id")),
                "title": meta_str(row.get("title")),
                "authors": meta_str(row.get("authors")),
                "rating": float(row["rating"]) if row.get("rating") is not None else 0.0,
                "categories": meta_str(row.get("categories")),
                "source": meta_str(row.get("source")),
            }
        )

    for start in tqdm(range(0, len(ids), batch_size), desc="Index batches"):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    return collection.count()


def smoke_query(
    collection: Collection,
    query: str,
    top_k: int,
) -> None:
    result = collection.query(query_texts=[query], n_results=top_k)
    docs = result.get("documents") or [[]]
    metas = result.get("metadatas") or [[]]

    print(f"\n=== smoke query ===\nquery: {query!r}\ntop_k: {top_k}\n")
    if not docs[0]:
        print("No results.")
        return

    for i, (doc, meta) in enumerate(zip(docs[0], metas[0])):
        print(f"#{i + 1} | {meta.get('title')} | rating={meta.get('rating')}")
        print((doc or "")[:250], "...\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Chroma index from books_reviews.jsonl",
    )
    parser.add_argument(
        "--no-rebuild",
        action="store_true",
        help="Do not delete existing collection; get or create instead",
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip smoke retrieval query after indexing",
    )
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Open existing collection and run smoke query only (no reindex)",
    )
    parser.add_argument(
        "--query",
        default=DEFAULT_SMOKE_QUERY,
        help=f"Smoke query text (default: {DEFAULT_SMOKE_QUERY!r})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    jsonl_path = _path_from_env("PROCESSED_DATA_PATH", DEFAULT_JSONL)
    chroma_dir = _path_from_env("CHROMA_PERSIST_DIR", DEFAULT_CHROMA_DIR)
    collection_name = _str_from_env("CHROMA_COLLECTION_NAME", DEFAULT_COLLECTION)
    embedding_model = _str_from_env("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    batch_size = _int_from_env("INDEX_BATCH_SIZE", DEFAULT_BATCH_SIZE)
    top_k = _int_from_env("TOP_K", DEFAULT_TOP_K)

    chroma_dir.mkdir(parents=True, exist_ok=True)

    print("=== build_index.py ===")
    print(f"jsonl:      {jsonl_path}")
    print(f"chroma:     {chroma_dir}")
    print(f"collection: {collection_name}")
    print(f"model:      {embedding_model}")
    print(f"batch_size: {batch_size}")
    print(f"top_k:      {top_k}")

    embed_fn = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    if args.smoke_only:
        collection = build_collection(
            client, embed_fn, collection_name, rebuild=False
        )
        print(f"collection count: {collection.count()}")
        smoke_query(collection, args.query, top_k)
        return

    if not jsonl_path.exists():
        raise FileNotFoundError(f"Processed JSONL not found: {jsonl_path}")

    rows = load_rows(jsonl_path)
    print(f"rows loaded: {len(rows)}")

    rebuild = not args.no_rebuild
    collection = build_collection(
        client, embed_fn, collection_name, rebuild=rebuild
    )
    print(f"collection ready: {collection.name} (rebuild={rebuild})")

    if rebuild or collection.count() == 0:
        count = index_rows(collection, rows, batch_size)
        print(f"done, count = {count}")
    else:
        print(
            f"skip indexing: collection already has {collection.count()} docs "
            "(use default rebuild or delete collection to reindex)"
        )

    if not args.skip_smoke:
        smoke_query(collection, args.query, top_k)


if __name__ == "__main__":
    main()

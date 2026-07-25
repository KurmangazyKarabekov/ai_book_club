#!/usr/bin/env python3
"""Prepare Baseline book-reviews dataset: join, filter, sample → JSONL."""

from __future__ import annotations

import json
import os
from pathlib import Path

import polars as pl
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_REVIEWS = PROJECT_ROOT / "data" / "Books_rating.csv"
DEFAULT_BOOKS = PROJECT_ROOT / "data" / "books_data.csv"
DEFAULT_OUT = PROJECT_ROOT / "data" / "processed" / "books_reviews.jsonl"
SAMPLE_SEED = 42
MIN_REVIEW_LEN = 50


def _path_from_env(key: str, default: Path) -> Path:
    value = os.getenv(key)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def normalize_title(col: str = "Title") -> pl.Expr:
    return (
        pl.col(col)
        .str.to_lowercase()
        .str.strip_chars()
        .str.replace_all(r"\s+", " ")
    )


def prepare(
    reviews_path: Path,
    books_path: Path,
    out_path: Path,
    sample_size: int,
) -> None:
    reviews_lf = pl.scan_csv(
        reviews_path,
        ignore_errors=True,
        schema_overrides={"review/score": pl.Float64},
    )
    books_lf = pl.scan_csv(books_path, ignore_errors=True)

    reviews_prep = reviews_lf.with_columns(normalize_title().alias("title_norm")).select(
        "Id",
        "Title",
        "title_norm",
        "review/text",
        "review/score",
    )

    books_dedup = (
        books_lf.with_columns(
            normalize_title().alias("title_norm"),
            pl.col("description").is_not_null().cast(pl.Int8).alias("_has_desc"),
        )
        .filter(pl.col("title_norm").is_not_null() & (pl.col("title_norm") != ""))
        .sort(["title_norm", "_has_desc"], descending=[False, True])
        .unique(subset=["title_norm"], keep="first")
        .select(
            "title_norm",
            pl.col("Title").alias("book_title"),
            "authors",
            "description",
            "categories",
        )
    )

    joined_lf = reviews_prep.join(books_dedup, on="title_norm", how="left")

    join_stats = joined_lf.select(
        pl.len().alias("total_reviews"),
        pl.col("book_title").is_not_null().sum().alias("matched"),
        pl.col("book_title").is_null().sum().alias("unmatched"),
        (pl.col("book_title").is_not_null().sum() / pl.len() * 100).alias("match_rate_pct"),
    ).collect(engine="streaming")

    matched_nulls = (
        joined_lf.filter(pl.col("book_title").is_not_null())
        .select(
            pl.len().alias("matched_reviews"),
            pl.col("description").null_count().alias("null_descriptions"),
            pl.col("categories").null_count().alias("null_categories"),
            (pl.col("description").null_count() / pl.len() * 100).alias("null_desc_pct"),
            (pl.col("categories").null_count() / pl.len() * 100).alias("null_cat_pct"),
        )
        .collect(engine="streaming")
    )

    usable_lf = (
        joined_lf.filter(pl.col("book_title").is_not_null())
        .filter(pl.col("review/text").is_not_null())
        .filter(pl.col("review/text").str.len_chars() >= MIN_REVIEW_LEN)
        .select(
            pl.col("Id").alias("book_id"),
            pl.col("Title").alias("title"),
            "authors",
            "description",
            "categories",
            pl.col("review/text").alias("review_text"),
            pl.col("review/score").alias("rating"),
            pl.lit("amazon_reviews").alias("source"),
        )
    )

    usable_df = usable_lf.collect(engine="streaming")
    usable_count = usable_df.height

    if sample_size > 0 and usable_count > sample_size:
        final_df = usable_df.sample(n=sample_size, seed=SAMPLE_SEED)
    else:
        final_df = usable_df

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in final_df.iter_rows(named=True):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    score_dist = (
        final_df.group_by("rating")
        .agg(pl.len().alias("count"))
        .sort("rating")
    )

    s = join_stats.row(0, named=True)
    m = matched_nulls.row(0, named=True)

    print("=== prepare_data.py ===")
    print(f"reviews: {reviews_path}")
    print(f"books:   {books_path}")
    print(f"output:  {out_path}")
    print()
    print(
        f"Match rate: {s['match_rate_pct']:.2f}%  "
        f"({s['matched']:,} / {s['total_reviews']:,})"
    )
    print(f"Unmatched: {s['unmatched']:,}")
    print(
        f"Among matched — null description: {m['null_desc_pct']:.2f}%, "
        f"null categories: {m['null_cat_pct']:.2f}%"
    )
    print(f"Usable (matched, review_text len >= {MIN_REVIEW_LEN}): {usable_count:,}")
    print(f"Written rows: {final_df.height:,}  (DATA_SAMPLE_SIZE={sample_size})")
    print()
    print("Score distribution (written sample):")
    print(score_dist)


def main() -> None:
    reviews_path = _path_from_env("REVIEWS_PATH", DEFAULT_REVIEWS)
    books_path = _path_from_env("BOOKS_PATH", DEFAULT_BOOKS)
    out_path = _path_from_env("PROCESSED_DATA_PATH", DEFAULT_OUT)
    sample_size = int(os.getenv("DATA_SAMPLE_SIZE", "50000"))

    if not reviews_path.exists():
        raise FileNotFoundError(f"Reviews file not found: {reviews_path}")
    if not books_path.exists():
        raise FileNotFoundError(f"Books file not found: {books_path}")

    prepare(reviews_path, books_path, out_path, sample_size)


if __name__ == "__main__":
    main()

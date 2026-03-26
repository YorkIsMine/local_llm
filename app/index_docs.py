"""
CLI для индексации документов в локальный RAG-пайплайн.

Использование:
    python -m app.index_docs <docs_path> [--strategy both|fixed|structural]
    python -m app.index_docs /path/to/docs --strategy structural

Эмбеддинги генерируются локально через Ollama (nomic-embed-text).
Индекс сохраняется в data/rag_index/.
"""

from __future__ import annotations

import argparse
import sys
import time

from app.config import get_settings
from app.rag.loader import load_documents
from app.rag.chunking import chunk_fixed, chunk_structural
from app.rag.embeddings import OllamaEmbeddings
from app.rag.index_store import save_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Индексация документов для локального RAG")
    parser.add_argument("docs_path", help="Путь к папке с документами")
    parser.add_argument(
        "--strategy",
        choices=["fixed", "structural", "both"],
        default="both",
        help="Стратегия чанкинга (default: both)",
    )
    args = parser.parse_args()

    settings = get_settings()

    print(f"Загрузка документов из: {args.docs_path}")
    documents = load_documents(args.docs_path)
    print(f"  Загружено документов: {len(documents)}")

    if not documents:
        print("Нет документов для индексации.")
        sys.exit(1)

    embedder = OllamaEmbeddings(
        base_url=settings.ollama_base_url,
        model=settings.rag_embedding_model,
    )

    strategies = (
        ["fixed", "structural"] if args.strategy == "both"
        else [args.strategy]
    )

    index_dir = settings.rag_index_dir

    for strategy in strategies:
        print(f"\nСтратегия: {strategy}")

        if strategy == "fixed":
            chunks = chunk_fixed(documents)
        else:
            chunks = chunk_structural(documents)

        print(f"  Чанков: {len(chunks)}")

        texts = [c.text for c in chunks]
        print(f"  Генерация эмбеддингов через Ollama ({settings.rag_embedding_model})...")

        t0 = time.time()
        embeddings = embedder.embed(texts)
        elapsed = time.time() - t0

        print(f"  Эмбеддинги: {embeddings.shape} за {elapsed:.1f} сек")

        save_dir = f"{index_dir}_{strategy}" if args.strategy == "both" else index_dir
        save_index(chunks, embeddings, save_dir)

    print("\nИндексация завершена!")
    print(f"Для запуска бота: python -m app.main")


if __name__ == "__main__":
    main()

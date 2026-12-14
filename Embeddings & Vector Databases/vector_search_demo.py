from __future__ import annotations

import re
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


HERE = Path(__file__).resolve().parent
PDF_PATH = HERE / "MACHINE LEARNING.pdf"
STORE_PATH = HERE / ".vector_search_data"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TEST_QUERIES = [
    "How do gradient descent and a cost function work together in linear regression?",
    "What is the difference between holdout validation and K-fold cross-validation?",
    "How does backpropagation update the weights in a neural network?",
    "When are K-Modes and K-Prototypes used for clustering?",
    "How does Q-learning balance exploration and exploitation?",
]


def load_topic_chunks() -> list[Document]:
    if not PDF_PATH.is_file():
        raise FileNotFoundError(f"Topic source PDF not found: {PDF_PATH}")

    pages = PyPDFLoader(str(PDF_PATH)).load()
    text_pages = []
    for page in pages:
        if not page.page_content.strip():
            continue
        page.metadata["source"] = PDF_PATH.name
        page.metadata["page"] = int(page.metadata.get("page", 0)) + 1
        text_pages.append(page)

    if not text_pages:
        raise ValueError(f"No searchable text was extracted from {PDF_PATH.name}.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        add_start_index=True,
    )
    chunks = splitter.split_documents(text_pages)
    if not chunks:
        raise ValueError(f"No chunks were created from {PDF_PATH.name}.")
    return chunks


def chunk_ids(chunks: list[Document]) -> list[str]:
    ids = []
    for index, chunk in enumerate(chunks):
        page = chunk.metadata.get("page", 0)
        start = chunk.metadata.get("start_index", index)
        ids.append(f"page-{page:03}-start-{start:06}")
    return ids


def make_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_chroma_store(
    chunks: list[Document],
    ids: list[str],
    embeddings: HuggingFaceEmbeddings,
) -> Chroma:
    persist_directory = STORE_PATH / "chroma"
    persist_directory.mkdir(parents=True, exist_ok=True)
    store = Chroma(
        collection_name="machine_learning_topic10",
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
        collection_metadata={"hnsw:space": "cosine"},
    )

    existing_ids = set(store.get()["ids"])
    new_documents = []
    new_ids = []
    for document, document_id in zip(chunks, ids):
        if document_id not in existing_ids:
            new_documents.append(document)
            new_ids.append(document_id)
    if new_documents:
        store.add_documents(documents=new_documents, ids=new_ids)
    return store


def print_scored_results(
    backend: str,
    query: str,
    results: list[tuple[Document, float]],
) -> None:
    print(f"\n{backend} | query: {query}")
    for rank, (document, score) in enumerate(results, start=1):
        source = document.metadata.get("source", PDF_PATH.name)
        page = document.metadata.get("page", "?")
        start = document.metadata.get("start_index", "?")
        snippet = re.sub(r"\s+", " ", document.page_content).strip()
        print(
            f"{rank}. distance={score:.4f} | {source}, page={page}, "
            f"chunk_offset={start}"
        )
        print(f"   {snippet[:260]}")


def print_documents(label: str, documents: list[Document]) -> None:
    print(f"\n{label}")
    for rank, document in enumerate(documents, start=1):
        source = document.metadata.get("source", PDF_PATH.name)
        page = document.metadata.get("page", "?")
        snippet = re.sub(r"\s+", " ", document.page_content).strip()
        print(f"{rank}. {source}, page={page}: {snippet[:260]}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    chunks = load_topic_chunks()
    ids = chunk_ids(chunks)
    print(f"Loaded {PDF_PATH.name}: {len(chunks)} chunks (500 chars, 50 overlap).")
    print(f"Using local embedding model: {EMBEDDING_MODEL}")

    embeddings = make_embeddings()
    chroma_store = get_chroma_store(chunks, ids, embeddings)
    faiss_store = FAISS.from_documents(chunks, embeddings)
    persisted_count = len(chroma_store.get()["ids"])
    if persisted_count < len(chunks):
        raise RuntimeError(
            f"Chroma persisted {persisted_count} of {len(chunks)} expected chunks."
        )
    print(f"Chroma persisted {persisted_count} chunks at: {STORE_PATH / 'chroma'}")
    print("FAISS index created in memory.")

    for query in TEST_QUERIES:
        print_scored_results(
            "Chroma cosine distance (lower is closer)",
            query,
            chroma_store.similarity_search_with_score(query, k=3),
        )
        print_scored_results(
            "FAISS L2 distance (lower is closer)",
            query,
            faiss_store.similarity_search_with_score(query, k=3),
        )

    diversity_query = "Explain how K-means clustering groups data points."
    print_scored_results(
        "FAISS similarity",
        diversity_query,
        faiss_store.similarity_search_with_score(diversity_query, k=3),
    )
    print_documents(
        "FAISS MMR (diversified results)",
        faiss_store.max_marginal_relevance_search(
            diversity_query,
            k=3,
            fetch_k=10,
            lambda_mult=0.5,
        ),
    )

    keyword_query = "Explain K-Prototypes for mixed categorical and numerical data."
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 5
    vector_retriever = faiss_store.as_retriever(search_kwargs={"k": 5})
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5],
    )
    print_documents(
        "BM25 + vector hybrid (weighted reciprocal-rank fusion)",
        hybrid_retriever.invoke(keyword_query)[:3],
    )


if __name__ == "__main__":
    main()

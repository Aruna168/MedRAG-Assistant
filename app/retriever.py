from pathlib import Path
from typing import Dict, List

import chromadb
from sentence_transformers import SentenceTransformer


def _get_collection_for_domain(domain: str):
    from chromadb.config import Settings

    persist_dir = Path("./chroma_store").resolve()
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.Client(Settings(persist_directory=persist_dir.as_posix()))
    # One collection per domain
    return client.get_or_create_collection(name=domain)


def detect_domain(query: str) -> str:
    q = query.lower()
    if "heart" in q:
        return "cardiology"
    if "kidney" in q:
        return "nephrology"
    if "tooth" in q or "dental" in q:
        return "dentistry"
    if "stomach" in q or "gut" in q:
        return "gastrology"
    return "general"


class Retriever:
    def __init__(self, domain: str, chroma_root: Path | None = None) -> None:
        base_dir = Path(__file__).resolve().parent
        self.chroma_root = Path("./chroma_store").resolve()
        self.domain = domain
        self.collection = _get_collection_for_domain(domain)
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, str | float | Dict[str, str]]]:
        query_vec = self.model.encode([query], convert_to_numpy=True).tolist()
        result = self.collection.query(query_embeddings=query_vec, n_results=top_k, include=["documents", "metadatas", "distances"])  # type: ignore[arg-type]

        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        items: List[Dict[str, str | float | Dict[str, str]]] = []
        for doc_text, meta, dist in zip(documents, metadatas, distances):
            # Chroma returns cosine distances; similarity score = 1 - distance
            score = 1.0 - float(dist)
            filename = meta.get("filename", "unknown") if isinstance(meta, dict) else "unknown"
            page_range = meta.get("page_range", "") if isinstance(meta, dict) else ""
            source = meta.get("source", filename) if isinstance(meta, dict) else filename
            page = meta.get("page", "") if isinstance(meta, dict) else ""
            source = f"{self.domain}/{filename}#{page_range}" if page_range else f"{self.domain}/{filename}"
            items.append({"text": doc_text, "source": source, "score": score, "metadata": {"source": str(source), "page": str(page)}})
        return items



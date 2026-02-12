import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import chromadb
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm


@dataclass
class Chunk:
    text: str
    page_start: int
    page_end: int


def iter_pdf_paths(data_dir: Path) -> List[Path]:
    pdf_paths: List[Path] = []
    if not data_dir.exists():
        return pdf_paths
    for path in sorted(data_dir.glob("**/*.pdf")):
        if path.is_file():
            pdf_paths.append(path)
    return pdf_paths


def infer_domain_from_filename(pdf_path: Path) -> str:
    stem = pdf_path.stem
    if "_" in stem:
        return stem.split("_", 1)[0].strip() or "general"
    if "-" in stem:
        return stem.split("-", 1)[0].strip() or "general"
    return "general"


def extract_pages_text(pdf_path: Path) -> List[str]:
    pages_text: List[str] = []
    with fitz.open(pdf_path.as_posix()) as doc:
        for page in doc:
            pages_text.append(page.get_text())
    return pages_text


def chunk_document_by_chars(
    pages_text: List[str],
    chunk_size: int = 1000,
    overlap: int = 200,
) -> List[Chunk]:
    chunks: List[Chunk] = []
    if not pages_text:
        return chunks

    # Flatten pages but keep mapping from character index to page number
    page_start_indices: List[int] = []
    full_text_parts: List[str] = []
    running_len = 0
    for idx, page_text in enumerate(pages_text):
        page_start_indices.append(running_len)
        full_text_parts.append(page_text)
        running_len += len(page_text)
    full_text = "".join(full_text_parts)

    def page_for_char(char_index: int) -> int:
        # Binary search could be used; linear is fine given page counts are small
        page_num = 0
        for i, start_idx in enumerate(page_start_indices):
            if start_idx <= char_index:
                page_num = i
            else:
                break
        return page_num

    start = 0
    text_len = len(full_text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end - start <= 0:
            break
        chunk_text = full_text[start:end]
        page_start = page_for_char(start)
        page_end = page_for_char(end - 1)
        chunks.append(Chunk(text=chunk_text, page_start=page_start + 1, page_end=page_end + 1))
        if end == text_len:
            break
        start = max(0, end - overlap)

    return chunks


def ensure_persist_directory(persist_directory: Path) -> None:
    persist_directory.mkdir(parents=True, exist_ok=True)


def get_chroma_collection(collection_name: str):
    # Single persistent store at ./chroma_store
    from chromadb.config import Settings

    persist_dir = Path("./chroma_store").resolve()
    ensure_persist_directory(persist_dir)
    client = chromadb.Client(Settings(persist_directory=persist_dir.as_posix()))
    collection = client.get_or_create_collection(name=collection_name)
    return collection


def embed_texts(model: SentenceTransformer, texts: List[str]) -> List[List[float]]:
    vectors = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return vectors.tolist()


def process_pdf_to_chroma(
    pdf_path: Path,
    data_dir: Path,
    model: SentenceTransformer,
) -> Tuple[str, int]:
    domain_name = infer_domain_from_filename(pdf_path)
    # Use one collection per domain inside single persistent store
    collection = get_chroma_collection(collection_name=domain_name)

    pages_text = extract_pages_text(pdf_path)
    chunks = chunk_document_by_chars(pages_text, chunk_size=1000, overlap=200)

    if not chunks:
        return domain_name, 0

    documents: List[str] = [c.text for c in chunks]
    metadatas: List[Dict[str, str]] = []
    ids: List[str] = []
    for idx, c in enumerate(chunks):
        page_range = f"{c.page_start}-{c.page_end}"
        metadatas.append(
            {
                "filename": pdf_path.name,
                "domain": domain_name,
                "page_range": page_range,
                # New standardized fields used for citations
                "source": pdf_path.name,
                "page": c.page_start,
            }
        )
        ids.append(str(uuid.uuid4()))

    embeddings = embed_texts(model, documents)

    # Add to collection
    collection.add(documents=documents, metadatas=metadatas, embeddings=embeddings, ids=ids)

    return domain_name, len(documents)


def save_metadata_json(domains: Iterable[str], output_path: Path) -> None:
    unique_domains = sorted(set(domains))
    payload = {"domains": unique_domains}
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def build_all_embeddings() -> Dict[str, int]:
    base_dir = Path(__file__).resolve().parent
    data_dir = (base_dir / "../data").resolve()
    # Using ./chroma_store persistent directory via get_chroma_collection
    metadata_json_path = (base_dir / "../metadata.json").resolve()

    pdf_paths = iter_pdf_paths(data_dir)
    if not pdf_paths:
        return {}

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    domain_to_count: Dict[str, int] = {}
    for pdf_path in tqdm(pdf_paths, desc="Processing PDFs", unit="pdf"):
        domain_name, count = process_pdf_to_chroma(pdf_path, data_dir, model)
        domain_to_count[domain_name] = domain_to_count.get(domain_name, 0) + count

    save_metadata_json(domain_to_count.keys(), metadata_json_path)
    return domain_to_count


if __name__ == "__main__":
    summary = build_all_embeddings()
    if summary:
        total = sum(summary.values())
        print(f"Embedded chunks: {total}")
        for domain, cnt in summary.items():
            print(f"  {domain}: {cnt}")
    else:
        print("No PDFs found to process.")



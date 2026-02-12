from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import chromadb
from chromadb.config import Settings
try:
    from langchain_huggingface import HuggingFaceEmbeddings # older/langchain monorepo
except Exception:
    from langchain_huggingface import HuggingFaceEmbeddings  # new split package
try:
    from langchain_community.vectorstores import Chroma  # older
except Exception:
    from langchain_community.vectorstores import Chroma  # new split package
from tqdm.auto import tqdm

from app.preprocess import extract_pages_text, chunk_document_by_chars, infer_domain_from_filename


def find_pdfs(data_dir: Path) -> List[Path]:
    return sorted([p for p in data_dir.rglob("*.pdf") if p.is_file()])


def group_by_domain(pdf_paths: List[Path]) -> Dict[str, List[Path]]:
    grouped: Dict[str, List[Path]] = {}
    for p in pdf_paths:
        dom = infer_domain_from_filename(p)
        grouped.setdefault(dom, []).append(p)
    return grouped


def get_device() -> str:
    try:
        import torch  # type: ignore

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def collection_exists_and_nonempty(persist_dir: Path, collection_name: str) -> bool:
    client = chromadb.Client(Settings(persist_directory=persist_dir.as_posix()))
    names = {c.name for c in client.list_collections()}
    if collection_name not in names:
        return False
    coll = client.get_collection(collection_name)
    try:
        return coll.count() > 0
    except Exception:
        return True


def build_domain(
    domain: str,
    pdfs: List[Path],
    persist_dir: Path,
    embeddings: HuggingFaceEmbeddings,
) -> int:
    if collection_exists_and_nonempty(persist_dir, domain):
        print(f"✔ Skipping '{domain}' (already built)")
        return 0

    vectordb = Chroma(
        collection_name=domain,
        embedding_function=embeddings,
        persist_directory=persist_dir.as_posix(),
    )

    total_chunks = 0
    for pdf_path in tqdm(pdfs, desc=f"{domain}: reading PDFs", unit="pdf"):
        pages = extract_pages_text(pdf_path)
        chunks = chunk_document_by_chars(pages, chunk_size=1000, overlap=200)
        if not chunks:
            continue
        texts: List[str] = []
        metadatas: List[Dict[str, str]] = []
        for c in chunks:
            texts.append(c.text)
            metadatas.append(
                {
                    "source": pdf_path.name,
                    "page": str(c.page_start),
                    "filename": pdf_path.name,
                    "domain": domain,
                }
            )
        # Embed and add in batches to show progress
        batch_size = 128
        for i in tqdm(range(0, len(texts), batch_size), desc=f"{domain}: embedding", unit="batch"):
            j = i + batch_size
            vectordb.add_texts(texts=texts[i:j], metadatas=metadatas[i:j])
        total_chunks += len(texts)

    vectordb.persist()
    print(f"✔ Built '{domain}' with {total_chunks} chunks")
    return total_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Chroma embeddings per domain")
    parser.add_argument("--domain", default="all", help="Domain name to build (or 'all')")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    data_dir = base / "data"
    persist_dir = base / "chroma_store"
    data_dir.mkdir(parents=True, exist_ok=True)
    persist_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )

    pdfs = find_pdfs(data_dir)
    grouped = group_by_domain(pdfs)

    domains_to_process: List[str]
    if args.domain.lower() == "all":
        domains_to_process = sorted(grouped.keys())
    else:
        domains_to_process = [args.domain]

    if not domains_to_process:
        print("No domains found to process.")
        return

    summary: Dict[str, int] = {}
    for dom in domains_to_process:
        dom_pdfs = grouped.get(dom, [])
        if not dom_pdfs:
            print(f"(info) No PDFs found for domain '{dom}', skipping")
            continue
        count = build_domain(dom, dom_pdfs, persist_dir, embeddings)
        summary[dom] = count

    total = sum(summary.values())
    print(f"Embedding build complete. Total new chunks: {total}")
    for dom, cnt in sorted(summary.items()):
        print(f"  {dom}: {cnt}")


if __name__ == "__main__":
    main()



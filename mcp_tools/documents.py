"""Local MiniLM sentence embeddings via CPU ONNX. Index lifetime is one call."""

from functools import lru_cache
from typing import Any

from mcp_tools.files import path


def extract_pdf_text(name: str) -> dict[str, Any]:
    """Read pages from a text PDF or UTF-8 file."""
    p = path(name, "documents")
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        r = PdfReader(p)
        if r.is_encrypted or len(r.pages) > 80:
            raise ValueError("Encrypted or large PDF")
        pages = [page.extract_text() or "" for page in r.pages]
    else:
        pages = [p.read_text("utf-8-sig")]
    if sum(map(len, pages)) > 200000 or not any(t.strip() for t in pages):
        raise ValueError("No text or too large")
    return dict(pages=pages)


@lru_cache(maxsize=1)
def encoder():
    from fastembed import TextEmbedding

    return TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=2)


def retrieve_document_context(
    sources: dict[str, list[str]],
    query: str,
    size: int = 800,
    overlap: int = 100,
    k: int = 5,
    semantic: bool = True,
) -> dict[str, Any]:
    """Retrieve diverse source passages using exact inner product search."""
    import faiss
    import numpy as np
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    if not (
        300 <= size <= 1500
        and 0 <= overlap < size // 2
        and 1 <= k <= 12
        and sum(len(t) for pages in sources.values() for t in pages) <= 400000
    ):
        raise ValueError("Invalid retrieval limits")
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks = [
        dict(source=name, page=i, text=t)
        for name, pages in sources.items()
        for i, page in enumerate(pages, 1)
        for t in splitter.split_text(" ".join(page.split()))
    ]
    if not 0 < len(chunks) <= 1200:
        raise ValueError("Check document length")
    texts = [x["text"] for x in chunks] + [query]
    if semantic:
        vectors = np.array(list(encoder().embed(texts, batch_size=16)), dtype="float32")
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectors = (
            TfidfVectorizer(max_features=4096, dtype=np.float32)
            .fit_transform(texts)
            .toarray()
        )
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors[:-1])
    scores, ids = index.search(vectors[-1:], len(chunks))
    ranked = [
        dict(**chunks[i], score=round(float(score), 4))
        for score, i in zip(scores[0], ids[0])
    ]
    chosen = []
    for row in ranked:
        if all(x["source"] != row["source"] for x in chosen):
            chosen.append(row)
    chosen.extend([r for r in ranked if r not in chosen][:k])
    return dict(
        hits=chosen[:k], method="MiniLM" if semantic else "TF-IDF", chunks=len(chunks)
    )

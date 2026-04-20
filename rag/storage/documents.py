from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import HTTPException, UploadFile
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.storage.catalog import (
    DEFAULT_CATEGORY,
    DEFAULT_COLLECTION_ID,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_SOURCE_TYPE,
    rebuild_collection_catalog,
)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "index"
RAW_DOCS_PATH = INDEX_DIR / "raw_documents.json"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
FAISS_DIR = INDEX_DIR / "faiss_index"


def get_embedding_model_name() -> str:
    return os.getenv("OLLAMA_EMBED_MODEL", "bge-m3").strip()


def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=get_embedding_model_name())


def ensure_rag_dirs() -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)


def _safe_stem(filename: str) -> str:
    stem = Path(filename).stem or "document"
    return re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff-]+", "_", stem).strip("_") or "document"


def _content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _read_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


async def save_uploaded_document(
    file: UploadFile,
    *,
    collection_id: str = DEFAULT_COLLECTION_ID,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    category: str = DEFAULT_CATEGORY,
    source_type: str = DEFAULT_SOURCE_TYPE,
) -> dict[str, Any]:
    ensure_rag_dirs()
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".txt", ".md", ".markdown"}:
        raise HTTPException(status_code=400, detail="Only .txt, .md, and .markdown files are supported for now.")
    raw_bytes = await file.read()
    try:
        content = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="Uploaded file must be UTF-8 encoded text.") from exc
    raw_docs = _read_json(RAW_DOCS_PATH)
    content_hash = _content_hash(content)
    for item in raw_docs:
        if item.get("content_hash") == content_hash:
            return {
                "filename": item["filename"],
                "doc_id": item["doc_id"],
                "saved_path": item["path"],
                "char_count": item["char_count"],
                "deduplicated": True,
                "duplicate_of": item["doc_id"],
                "collection_id": item.get("collection_id", collection_id),
                "collection_name": item.get("collection_name", collection_name),
                "category": item.get("category", category),
                "source_type": item.get("source_type", source_type),
            }
    doc_id = f"{_safe_stem(file.filename or 'document')}_{uuid.uuid4().hex[:8]}"
    saved_path = UPLOADS_DIR / f"{doc_id}{suffix}"
    saved_path.write_text(content, encoding="utf-8")
    raw_docs.append(
        {
            "doc_id": doc_id,
            "filename": file.filename or saved_path.name,
            "path": str(saved_path),
            "char_count": len(content),
            "content": content,
            "content_hash": content_hash,
            "collection_id": collection_id or DEFAULT_COLLECTION_ID,
            "collection_name": collection_name or DEFAULT_COLLECTION_NAME,
            "category": category or DEFAULT_CATEGORY,
            "source_type": source_type or DEFAULT_SOURCE_TYPE,
        }
    )
    _write_json(RAW_DOCS_PATH, raw_docs)
    rebuild_collection_catalog()
    return {
        "filename": file.filename or saved_path.name,
        "doc_id": doc_id,
        "saved_path": str(saved_path),
        "char_count": len(content),
        "deduplicated": False,
        "duplicate_of": None,
        "collection_id": collection_id or DEFAULT_COLLECTION_ID,
        "collection_name": collection_name or DEFAULT_COLLECTION_NAME,
        "category": category or DEFAULT_CATEGORY,
        "source_type": source_type or DEFAULT_SOURCE_TYPE,
    }


def list_documents() -> list[dict[str, Any]]:
    ensure_rag_dirs()
    return [
        {
            "doc_id": item["doc_id"],
            "filename": item["filename"],
            "char_count": item["char_count"],
            "path": item["path"],
            "content_hash": item.get("content_hash", ""),
            "collection_id": item.get("collection_id", DEFAULT_COLLECTION_ID),
            "collection_name": item.get("collection_name", DEFAULT_COLLECTION_NAME),
            "category": item.get("category", DEFAULT_CATEGORY),
            "source_type": item.get("source_type", DEFAULT_SOURCE_TYPE),
        }
        for item in _read_json(RAW_DOCS_PATH)
    ]


def load_chunk_records(collection_id: str | None = None) -> list[dict[str, Any]]:
    ensure_rag_dirs()
    chunks = _read_json(CHUNKS_PATH)
    if collection_id:
        return [item for item in chunks if item.get("collection_id") == collection_id]
    return chunks


def get_document_detail(doc_id: str, preview_chars: int = 3000) -> dict[str, Any]:
    ensure_rag_dirs()
    for item in _read_json(RAW_DOCS_PATH):
        if item["doc_id"] == doc_id:
            chunk_count = sum(1 for chunk in load_chunk_records() if chunk.get("doc_id") == doc_id)
            return {
                "doc_id": item["doc_id"],
                "filename": item["filename"],
                "char_count": item["char_count"],
                "path": item["path"],
                "content_hash": item.get("content_hash", ""),
                "chunk_count": chunk_count,
                "preview": item.get("content", "")[: max(preview_chars, 200)],
                "collection_id": item.get("collection_id", DEFAULT_COLLECTION_ID),
                "collection_name": item.get("collection_name", DEFAULT_COLLECTION_NAME),
                "category": item.get("category", DEFAULT_CATEGORY),
                "source_type": item.get("source_type", DEFAULT_SOURCE_TYPE),
            }
    raise HTTPException(status_code=404, detail="Document not found.")


def delete_document(doc_id: str) -> dict[str, Any]:
    ensure_rag_dirs()
    raw_docs = _read_json(RAW_DOCS_PATH)
    target = None
    remaining: list[dict[str, Any]] = []
    for item in raw_docs:
        if item["doc_id"] == doc_id:
            target = item
        else:
            remaining.append(item)
    if target is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    path = Path(target["path"])
    if path.exists():
        path.unlink()
    _write_json(RAW_DOCS_PATH, remaining)
    rebuild_collection_catalog()
    return {"deleted": True, "doc_id": doc_id, "filename": target["filename"], "requires_rebuild": True}


def deduplicate_documents() -> dict[str, Any]:
    ensure_rag_dirs()
    raw_docs = _read_json(RAW_DOCS_PATH)
    seen_hashes: dict[str, str] = {}
    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    for item in raw_docs:
        content_hash = item.get("content_hash") or _content_hash(item.get("content", ""))
        item["content_hash"] = content_hash
        if content_hash in seen_hashes:
            removed.append({"doc_id": item["doc_id"], "filename": item["filename"], "duplicate_of": seen_hashes[content_hash]})
            path = Path(item["path"])
            if path.exists():
                path.unlink()
            continue
        seen_hashes[content_hash] = item["doc_id"]
        kept.append(item)
    _write_json(RAW_DOCS_PATH, kept)
    rebuild_collection_catalog()
    return {"removed_count": len(removed), "removed": removed, "requires_rebuild": len(removed) > 0}


def rebuild_local_index(chunk_size: int = 500, overlap: int = 80) -> dict[str, Any]:
    ensure_rag_dirs()
    raw_docs = _read_json(RAW_DOCS_PATH)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap, separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " ", ""])
    all_chunks: list[dict[str, Any]] = []
    all_documents: list[Document] = []
    seen_hashes: set[str] = set()
    indexed_documents = 0
    duplicate_documents = 0
    for doc in raw_docs:
        content_hash = doc.get("content_hash") or _content_hash(doc["content"])
        if content_hash in seen_hashes:
            duplicate_documents += 1
            continue
        seen_hashes.add(content_hash)
        indexed_documents += 1
        source_document = Document(
            page_content=doc["content"],
            metadata={
                "doc_id": doc["doc_id"],
                "filename": doc["filename"],
                "source_path": doc["path"],
                "collection_id": doc.get("collection_id", DEFAULT_COLLECTION_ID),
                "collection_name": doc.get("collection_name", DEFAULT_COLLECTION_NAME),
                "category": doc.get("category", DEFAULT_CATEGORY),
                "source_type": doc.get("source_type", DEFAULT_SOURCE_TYPE),
            },
        )
        chunks = splitter.split_documents([source_document])
        for index, chunk in enumerate(chunks, start=1):
            chunk_id = f"{doc['doc_id']}_chunk_{index:04d}"
            chunk.metadata["chunk_id"] = chunk_id
            chunk.metadata["order"] = index
            all_documents.append(chunk)
            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc["doc_id"],
                    "filename": doc["filename"],
                    "order": index,
                    "text": chunk.page_content,
                    "collection_id": doc.get("collection_id", DEFAULT_COLLECTION_ID),
                    "collection_name": doc.get("collection_name", DEFAULT_COLLECTION_NAME),
                    "category": doc.get("category", DEFAULT_CATEGORY),
                    "source_type": doc.get("source_type", DEFAULT_SOURCE_TYPE),
                    "metadata": {"char_count": len(chunk.page_content)},
                }
            )
    _write_json(CHUNKS_PATH, all_chunks)
    if FAISS_DIR.exists():
        for item in FAISS_DIR.iterdir():
            if item.is_file():
                item.unlink()
    else:
        FAISS_DIR.mkdir(parents=True, exist_ok=True)
    if all_documents:
        vectorstore = FAISS.from_documents(all_documents, get_embeddings())
        vectorstore.save_local(str(FAISS_DIR))
    rebuild_collection_catalog()
    return {"documents": len(raw_docs), "indexed_documents": indexed_documents, "duplicate_documents": duplicate_documents, "chunks": len(all_chunks), "chunk_size": chunk_size, "overlap": overlap, "index_path": str(FAISS_DIR), "embedding_model": get_embedding_model_name()}


def get_index_status() -> dict[str, Any]:
    ensure_rag_dirs()
    raw_docs = _read_json(RAW_DOCS_PATH)
    chunks = _read_json(CHUNKS_PATH)
    unique_hashes = {item.get("content_hash") or _content_hash(item["content"]) for item in raw_docs}
    return {"documents": len(raw_docs), "chunks": len(chunks), "duplicate_documents": max(len(raw_docs) - len(unique_hashes), 0), "uploads_dir": str(UPLOADS_DIR), "index_path": str(FAISS_DIR), "embedding_model": get_embedding_model_name()}


def load_vectorstore() -> FAISS:
    ensure_rag_dirs()
    if not FAISS_DIR.exists():
        raise HTTPException(status_code=400, detail="FAISS index does not exist yet. Please run /rag/rebuild first.")
    return FAISS.load_local(str(FAISS_DIR), get_embeddings(), allow_dangerous_deserialization=True)

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_ollama import ChatOllama

from rag.core.runtime import get_fast_model


BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / 'data'
INDEX_DIR = DATA_DIR / 'index'
COLLECTIONS_PATH = INDEX_DIR / 'collections.json'
RAW_DOCS_PATH = INDEX_DIR / 'raw_documents.json'

DEFAULT_COLLECTION_ID = 'default'
DEFAULT_COLLECTION_NAME = 'default_knowledge_base'
DEFAULT_CATEGORY = 'novel'
DEFAULT_SOURCE_TYPE = 'text'

_MOJIBAKE_PATTERN = re.compile(r'[ÃÂâ€™â€œâ€æçèéêëîïôöùûœžŸ]')


def _read_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding='utf-8'))


def _write_json(path: Path, payload: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def _sanitize_id(value: str, fallback: str) -> str:
    clean = re.sub(r'[^a-zA-Z0-9_-]+', '-', str(value or '').strip()).strip('-').lower()
    return clean or fallback


def _looks_broken(text: str) -> bool:
    clean = str(text or '').strip()
    return not clean or bool(_MOJIBAKE_PATTERN.search(clean))


def _guess_collection_from_doc(doc: dict[str, Any]) -> dict[str, str]:
    return {
        'collection_id': _sanitize_id(doc.get('collection_id', '') or DEFAULT_COLLECTION_ID, DEFAULT_COLLECTION_ID),
        'collection_name': str(doc.get('collection_name', '') or DEFAULT_COLLECTION_NAME).strip() or DEFAULT_COLLECTION_NAME,
        'category': str(doc.get('category', '') or DEFAULT_CATEGORY).strip().lower() or DEFAULT_CATEGORY,
        'source_type': str(doc.get('source_type', '') or DEFAULT_SOURCE_TYPE).strip().lower() or DEFAULT_SOURCE_TYPE,
    }


def _safe_preview(text: str, limit: int = 400) -> str:
    return re.sub(r'\s+', ' ', str(text or '').strip())[:limit]


def _extract_text_evidence(doc: dict[str, Any]) -> str:
    content = str(doc.get('content', '') or '')
    if not content:
        return ''
    sections: list[str] = []
    size = len(content)
    slice_size = min(900, max(200, size // 12))
    positions = [0]
    if size > slice_size * 3:
        positions.extend([max(size // 3 - slice_size // 2, 0), max((size * 2) // 3 - slice_size // 2, 0)])
    positions.append(max(size - slice_size, 0))
    seen: set[str] = set()
    for pos in positions:
        sample = _safe_preview(content[pos : pos + slice_size], limit=500)
        if sample and sample not in seen:
            seen.add(sample)
            sections.append(sample)
    return '\n'.join(sections[:4])


def _extract_table_evidence(doc: dict[str, Any]) -> str:
    lines = [line.strip() for line in str(doc.get('content', '') or '').splitlines() if line.strip()]
    if not lines:
        return ''
    return '\n'.join(lines[:8])[:1200]


def _document_heuristic_summary(doc: dict[str, Any]) -> str:
    source_type = str(doc.get('source_type', DEFAULT_SOURCE_TYPE)).lower()
    if source_type == 'table':
        evidence = _extract_table_evidence(doc)
        return (
            f"Document {doc.get('filename') or doc.get('doc_id')} is a table-like data source. "
            f"It is better for field lookup, row filtering, and metric questions. "
            f"Preview: {evidence or 'No preview available.'}"
        )
    evidence = _extract_text_evidence(doc)
    return (
        f"Document {doc.get('filename') or doc.get('doc_id')} is a {doc.get('category', DEFAULT_CATEGORY)} text source. "
        f"It is better for content understanding, plot lookup, and topic summarization. "
        f"Preview: {evidence or 'No preview available.'}"
    )


def _document_llm_summary(doc: dict[str, Any], model: str) -> str:
    source_type = str(doc.get('source_type', DEFAULT_SOURCE_TYPE)).lower()
    evidence = _extract_table_evidence(doc) if source_type == 'table' else _extract_text_evidence(doc)
    llm = ChatOllama(model=get_fast_model(model or ''), temperature=0)
    prompt = f"""
You are a document summarizer for a knowledge routing system.
Write a concise Chinese summary for this single document.

Requirements:
1. Say what this document mainly contains
2. Say what kinds of questions it can answer
3. Say what kinds of questions it is not reliable for
4. Keep it around 80-140 Chinese characters

Document metadata:
- filename: {doc.get('filename')}
- doc_id: {doc.get('doc_id')}
- category: {doc.get('category', DEFAULT_CATEGORY)}
- source_type: {source_type}

Document evidence:
{evidence or 'No evidence available'}
""".strip()
    result = llm.invoke(prompt)
    return str(result.content or '').strip()


def _collection_heuristic_summary(collection: dict[str, Any], docs: list[dict[str, Any]]) -> str:
    filenames = ', '.join(doc.get('filename', doc.get('doc_id', '-')) for doc in docs[:5]) or 'no documents'
    doc_summaries = ' '.join(_safe_preview(doc.get('summary', ''), 160) for doc in docs[:3] if doc.get('summary'))
    return (
        f"Knowledge base {collection.get('collection_name') or collection.get('collection_id')} "
        f"contains {len(docs)} document(s), category={collection.get('category', DEFAULT_CATEGORY)}, "
        f"source_types={','.join(collection.get('source_types') or [DEFAULT_SOURCE_TYPE])}. "
        f"Representative files: {filenames}. {doc_summaries}".strip()
    )


def _collection_llm_summary(collection: dict[str, Any], docs: list[dict[str, Any]], model: str) -> str:
    llm = ChatOllama(model=get_fast_model(model or ''), temperature=0)
    doc_digest = []
    for doc in docs[:8]:
        doc_digest.append(
            '\n'.join(
                [
                    f"filename: {doc.get('filename')}",
                    f"doc_id: {doc.get('doc_id')}",
                    f"category: {doc.get('category', DEFAULT_CATEGORY)}",
                    f"source_type: {doc.get('source_type', DEFAULT_SOURCE_TYPE)}",
                    f"document_summary: {doc.get('summary') or _document_heuristic_summary(doc)}",
                ]
            )
        )
    prompt = f"""
You are building a stable collection-level summary for knowledge routing.
Use the document summaries below to describe the whole knowledge base in Chinese.

Requirements:
1. Explain what the knowledge base mainly contains
2. Explain what kinds of questions it is suitable for
3. Explain what kinds of questions it is not suitable for
4. Keep it around 120-180 Chinese characters
5. Base your answer on the document summaries, not raw guessing

Collection metadata:
- collection_name: {collection.get('collection_name') or collection.get('collection_id')}
- collection_id: {collection.get('collection_id')}
- category: {collection.get('category', DEFAULT_CATEGORY)}
- source_types: {', '.join(collection.get('source_types') or [DEFAULT_SOURCE_TYPE])}
- document_count: {len(docs)}

Document summaries:
{chr(10).join(doc_digest) or 'No document summaries available'}
""".strip()
    result = llm.invoke(prompt)
    return str(result.content or '').strip()


def sync_document_collection_metadata() -> list[dict[str, Any]]:
    docs = _read_json(RAW_DOCS_PATH)
    changed = False
    for doc in docs:
        inferred = _guess_collection_from_doc(doc)
        for key, value in inferred.items():
            if doc.get(key) != value:
                doc[key] = value
                changed = True
        if 'summary' not in doc:
            doc['summary'] = ''
            changed = True
        if 'summary_status' not in doc:
            doc['summary_status'] = 'missing'
            changed = True
    if changed:
        _write_json(RAW_DOCS_PATH, docs)
    return docs


def _ensure_document_summaries(
    docs: list[dict[str, Any]],
    default_model: str = '',
    *,
    collection_id: str | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    changed = False
    for doc in docs:
        if collection_id and doc.get('collection_id') != collection_id:
            continue
        summary = str(doc.get('summary', '')).strip()
        if not force and summary and not _looks_broken(summary):
            continue
        try:
            doc['summary'] = _document_llm_summary(doc, default_model)
            doc['summary_status'] = 'generated'
        except Exception:
            doc['summary'] = _document_heuristic_summary(doc)
            doc['summary_status'] = 'heuristic'
        changed = True
    if changed:
        _write_json(RAW_DOCS_PATH, docs)
    return docs


def rebuild_collection_catalog(
    default_model: str = '',
    *,
    collection_id: str | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    docs = _ensure_document_summaries(
        sync_document_collection_metadata(),
        default_model,
        collection_id=collection_id,
        force=force,
    )
    existing_map = {item.get('collection_id'): item for item in _read_json(COLLECTIONS_PATH)}
    collection_map: dict[str, dict[str, Any]] = {}
    for doc in docs:
        meta = _guess_collection_from_doc(doc)
        bucket = collection_map.setdefault(
            meta['collection_id'],
            {
                'collection_id': meta['collection_id'],
                'collection_name': meta['collection_name'],
                'category': meta['category'],
                'source_types': [],
                'doc_ids': [],
                'doc_count': 0,
                'summary': '',
                'summary_status': 'missing',
                'document_summaries': [],
            },
        )
        if meta['source_type'] not in bucket['source_types']:
            bucket['source_types'].append(meta['source_type'])
        bucket['doc_ids'].append(doc['doc_id'])
        bucket['doc_count'] += 1
        bucket['document_summaries'].append(
            {
                'doc_id': doc.get('doc_id'),
                'filename': doc.get('filename'),
                'source_type': doc.get('source_type', DEFAULT_SOURCE_TYPE),
                'summary': doc.get('summary', ''),
                'summary_status': doc.get('summary_status', 'missing'),
            }
        )

    collections = list(collection_map.values())
    for collection in collections:
        if collection_id and collection['collection_id'] != collection_id:
            existing = existing_map.get(collection['collection_id'], {})
            if existing:
                collection['summary'] = existing.get('summary', collection['summary'])
                collection['summary_status'] = existing.get('summary_status', collection['summary_status'])
            continue

        docs_in_collection = [doc for doc in docs if doc.get('collection_id') == collection['collection_id']]
        existing = existing_map.get(collection['collection_id'], {})
        existing_summary = str(existing.get('summary', '')).strip()
        if not force and existing_summary and not _looks_broken(existing_summary):
            collection['summary'] = existing_summary
            collection['summary_status'] = existing.get('summary_status', 'generated')
            continue
        try:
            collection['summary'] = _collection_llm_summary(collection, docs_in_collection, default_model)
            collection['summary_status'] = 'generated'
        except Exception:
            collection['summary'] = _collection_heuristic_summary(collection, docs_in_collection)
            collection['summary_status'] = 'heuristic'
    _write_json(COLLECTIONS_PATH, collections)
    return collections


def list_knowledge_bases(default_model: str = '') -> list[dict[str, Any]]:
    collections = _read_json(COLLECTIONS_PATH)
    if not collections:
        return rebuild_collection_catalog(default_model)
    docs = sync_document_collection_metadata()
    doc_count_by_collection: dict[str, int] = {}
    for doc in docs:
        collection_id = doc.get('collection_id', DEFAULT_COLLECTION_ID)
        doc_count_by_collection[collection_id] = doc_count_by_collection.get(collection_id, 0) + 1
    changed = False
    for collection in collections:
        expected_count = doc_count_by_collection.get(collection['collection_id'], 0)
        if collection.get('doc_count') != expected_count:
            collection['doc_count'] = expected_count
            changed = True
        if _looks_broken(collection.get('summary', '')):
            changed = True
    if changed:
        return rebuild_collection_catalog(default_model)
    return collections


def ensure_collection_summary(collection_id: str, default_model: str = '') -> dict[str, Any] | None:
    collections = list_knowledge_bases(default_model)
    target = next((item for item in collections if item['collection_id'] == collection_id), None)
    if target is None:
        return None
    if str(target.get('summary', '')).strip() and not _looks_broken(target.get('summary', '')):
        return target
    rebuilt = rebuild_collection_catalog(default_model)
    return next((item for item in rebuilt if item['collection_id'] == collection_id), None)


def ensure_all_collection_summaries(default_model: str = '') -> list[dict[str, Any]]:
    collections = list_knowledge_bases(default_model)
    if any(_looks_broken(item.get('summary', '')) for item in collections):
        return rebuild_collection_catalog(default_model)
    return collections


def get_collection_summary_status(default_model: str = '') -> list[dict[str, Any]]:
    collections = list_knowledge_bases(default_model)
    status_items: list[dict[str, Any]] = []
    for item in collections:
        document_summaries = list(item.get('document_summaries') or [])
        status_items.append(
            {
                **item,
                'document_summary_counts': {
                    'generated': sum(1 for doc in document_summaries if doc.get('summary_status') == 'generated'),
                    'heuristic': sum(1 for doc in document_summaries if doc.get('summary_status') == 'heuristic'),
                    'missing': sum(1 for doc in document_summaries if doc.get('summary_status') in {'missing', '', None}),
                },
            }
        )
    return status_items


def rebuild_collection_summaries(
    *,
    collection_id: str | None = None,
    default_model: str = '',
    force: bool = False,
) -> dict[str, Any]:
    target_collection_id = _sanitize_id(collection_id, DEFAULT_COLLECTION_ID) if collection_id else None
    rebuild_collection_catalog(
        default_model,
        collection_id=target_collection_id,
        force=force,
    )
    filtered = [
        item
        for item in get_collection_summary_status(default_model)
        if not target_collection_id or item.get('collection_id') == target_collection_id
    ]
    return {
        'count': len(filtered),
        'collection_id': target_collection_id,
        'force': force,
        'collections': filtered,
    }

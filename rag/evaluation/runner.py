from __future__ import annotations

import json
import re
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_ollama import ChatOllama

from rag.core.tracing import traceable

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
NUMBER_PATTERN = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def list_eval_datasets() -> list[dict[str, Any]]:
    if not DATA_DIR.exists():
        return []
    datasets: list[dict[str, Any]] = []
    for dataset_dir in sorted(item for item in DATA_DIR.iterdir() if item.is_dir()):
        split_files = sorted(dataset_dir.glob("*.jsonl"))
        if not split_files:
            continue
        splits: list[dict[str, Any]] = []
        sample_question = ""
        for split_file in split_files:
            rows = _read_jsonl(split_file)
            if rows and not sample_question:
                sample_question = str(rows[0].get("question", "")).strip()
            splits.append({"split": split_file.stem, "count": len(rows), "path": str(split_file)})
        datasets.append({"name": dataset_dir.name, "path": str(dataset_dir), "splits": splits, "sample_question": sample_question})
    return datasets


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower().replace(",", ""))


def _extract_first_number(text: str) -> float | None:
    match = NUMBER_PATTERN.search(str(text or ""))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _score_prediction(prediction: str, golden_answers: list[str]) -> dict[str, Any]:
    normalized_prediction = _normalize_text(prediction)
    normalized_goldens = [_normalize_text(item) for item in golden_answers if str(item).strip()]
    exact_match = normalized_prediction in normalized_goldens
    prediction_number = _extract_first_number(prediction)
    numeric_match = False
    relative_error = None
    if prediction_number is not None:
        candidate_errors: list[float] = []
        for golden in golden_answers:
            golden_number = _extract_first_number(golden)
            if golden_number is None:
                continue
            error = abs(prediction_number - golden_number) if golden_number == 0 else abs(prediction_number - golden_number) / abs(golden_number)
            candidate_errors.append(error)
        if candidate_errors:
            relative_error = min(candidate_errors)
            numeric_match = relative_error <= 0.05
    return {"exact_match": exact_match, "numeric_match": numeric_match, "correct": exact_match or numeric_match, "relative_error": relative_error}


def _build_eval_prompt(question: str, context: str) -> str:
    return f"""
You are evaluating a question-answering system on an English reasoning dataset.
Answer the question using only the provided context facts.
If possible, return a concise final answer with the value and unit.
Do not explain your reasoning unless absolutely necessary.

Question:
{question}

Context:
{context}
""".strip()


@traceable(name="eval.run_dataset_eval")
def run_dataset_eval(*, dataset: str, split: str, model: str, limit: int = 10, temperature: float = 0.0) -> dict[str, Any]:
    dataset_path = DATA_DIR / dataset / f"{split}.jsonl"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset split not found: {dataset_path}")
    rows = _read_jsonl(dataset_path)
    selected_rows = rows[:limit]
    llm = ChatOllama(model=model, temperature=temperature)
    started = perf_counter()
    details: list[dict[str, Any]] = []
    correct = 0
    exact_match_count = 0
    numeric_match_count = 0
    total_latency = 0.0
    for row in selected_rows:
        question = str(row.get("question", "")).strip()
        golden_answers = [str(item).strip() for item in row.get("golden_answers", [])]
        context = str((row.get("metadata", {}) or {}).get("context", "")).strip()
        example_started = perf_counter()
        response = llm.invoke(_build_eval_prompt(question, context))
        latency = perf_counter() - example_started
        total_latency += latency
        prediction = str(response.content or "").strip()
        score = _score_prediction(prediction, golden_answers)
        if score["correct"]:
            correct += 1
        if score["exact_match"]:
            exact_match_count += 1
        if score["numeric_match"]:
            numeric_match_count += 1
        details.append({"id": row.get("id"), "question": question, "prediction": prediction, "golden_answers": golden_answers, "correct": score["correct"], "exact_match": score["exact_match"], "numeric_match": score["numeric_match"], "relative_error": score["relative_error"], "latency_seconds": round(latency, 4)})
    total = len(selected_rows)
    total_seconds = perf_counter() - started
    return {"dataset": dataset, "split": split, "model": model, "limit": limit, "evaluated": total, "correct": correct, "accuracy": round(correct / total, 4) if total else 0.0, "exact_match": round(exact_match_count / total, 4) if total else 0.0, "numeric_match": round(numeric_match_count / total, 4) if total else 0.0, "avg_latency_seconds": round(total_latency / total, 4) if total else 0.0, "total_seconds": round(total_seconds, 4), "details": details}

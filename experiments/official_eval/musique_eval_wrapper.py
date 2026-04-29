import json
import sys
from pathlib import Path
from typing import Any


MUSIQUE_ROOT = Path(__file__).resolve().parents[2] / "data" / "musique"
if str(MUSIQUE_ROOT) not in sys.path:
    sys.path.append(str(MUSIQUE_ROOT))

from metrics.answer import compute_exact, compute_f1, metric_max_over_ground_truths  # type: ignore


def normalize_answer(text: str) -> str:
    from metrics.answer import normalize_answer as _normalize_answer  # type: ignore

    return _normalize_answer(text)


def _gold_answers(gold_item: Any) -> list[str]:
    if isinstance(gold_item, dict):
        aliases = gold_item.get("answer_aliases", []) or []
        return [gold_item.get("answer", "")] + list(aliases)
    return [str(gold_item or "")]


def evaluate_single(prediction: str, gold_item: Any) -> dict[str, float]:
    answers = _gold_answers(gold_item)
    return {
        "em": float(metric_max_over_ground_truths(compute_exact, prediction, answers)),
        "f1": float(metric_max_over_ground_truths(compute_f1, prediction, answers)),
    }


def evaluate_predictions(predictions: dict[str, str], gold: dict[str, Any]) -> dict[str, float]:
    total = len(gold)
    if total == 0:
        return {"em": 0.0, "f1": 0.0, "prec": 0.0, "recall": 0.0, "n": 0, "missing": 0}

    em_sum = 0.0
    f1_sum = 0.0
    missing = 0
    for query_id, gold_item in gold.items():
        prediction = predictions.get(query_id, "")
        if query_id not in predictions:
            missing += 1
        metrics = evaluate_single(prediction, gold_item)
        em_sum += metrics["em"]
        f1_sum += metrics["f1"]

    return {
        "em": em_sum / total,
        "f1": f1_sum / total,
        "prec": 0.0,
        "recall": 0.0,
        "n": total,
        "missing": missing,
    }


def save_predictions(predictions: dict[str, str], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(predictions, handle, indent=2, ensure_ascii=False)


def save_gold(gold: dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(gold, handle, indent=2, ensure_ascii=False)

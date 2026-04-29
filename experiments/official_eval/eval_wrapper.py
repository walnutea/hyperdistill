"""
Unified Evaluation Wrapper

All experiment scripts should call this module after running to produce
standardized EM/F1 metrics using the official HotpotQA evaluation functions.

Usage:
    from experiments.official_eval.eval_wrapper import (
        evaluate_predictions,
        save_predictions,
        save_gold,
        official_em,
        official_f1,
    )

    # After running experiment, save predictions
    save_predictions(pred_dict, "path/to/predictions.json")
    save_gold(gold_dict, "path/to/gold.json")

    # Evaluate
    metrics = evaluate_predictions(pred_dict, gold_dict)
    print(f"EM: {metrics['em']:.1%}, F1: {metrics['f1']:.1%}")
"""
import json
import sys
from pathlib import Path
from collections import Counter
import re
import string


# ── Official HotpotQA Normalize & Score Functions ─────────────────

def normalize_answer(s: str) -> str:
    """Official HotpotQA normalization (lowercasing + article/punct removal)."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def official_em(prediction: str, ground_truth: str) -> float:
    """Official Exact Match: strict equality after normalization."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def official_f1(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    """Official F1: token-level Counter-based F1 over full text.
    
    Returns: (f1, precision, recall)
    """
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    ZERO_METRIC = (0.0, 0.0, 0.0)

    # Special handling for yes/no/noanswer
    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


# ── Batch Evaluation ─────────────────────────────────────────────

def evaluate_predictions(
    predictions: dict[str, str],
    gold: dict[str, str],
) -> dict[str, float]:
    """
    Evaluate predictions against gold answers using official metrics.
    
    Args:
        predictions: {query_id: predicted_answer}
        gold: {query_id: ground_truth_answer}
    
    Returns:
        {"em": float, "f1": float, "prec": float, "recall": float, "n": int}
    """
    metrics = {"em": 0.0, "f1": 0.0, "prec": 0.0, "recall": 0.0}
    missing = 0

    for qid, gt_answer in gold.items():
        if qid not in predictions:
            missing += 1
            continue
        pred = predictions[qid]
        metrics["em"] += official_em(pred, gt_answer)
        f1, prec, recall = official_f1(pred, gt_answer)
        metrics["f1"] += f1
        metrics["prec"] += prec
        metrics["recall"] += recall

    N = len(gold)
    if N > 0:
        for k in ["em", "f1", "prec", "recall"]:
            metrics[k] /= N

    metrics["n"] = N
    metrics["missing"] = missing
    return metrics


def evaluate_from_files(pred_file: str, gold_file: str) -> dict[str, float]:
    """Evaluate from prediction and gold JSON files."""
    with open(pred_file) as f:
        predictions = json.load(f)
    with open(gold_file) as f:
        gold_data = json.load(f)

    # Support official format (list of dicts) or simple dict
    if isinstance(gold_data, list):
        gold = {dp["_id"]: dp["answer"] for dp in gold_data}
    elif isinstance(gold_data, dict):
        gold = gold_data
    else:
        raise ValueError(f"Unsupported gold format: {type(gold_data)}")

    return evaluate_predictions(predictions, gold)


# ── Save Utilities ───────────────────────────────────────────────

def save_predictions(predictions: dict[str, str], path: str):
    """Save predictions in official format: {query_id: answer}."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)


def save_gold(gold: dict[str, str], path: str):
    """Save gold answers: {query_id: answer}."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(gold, f, ensure_ascii=False, indent=2)


# ── Per-Query Evaluation (for detailed results) ─────────────────

def evaluate_single(prediction: str, ground_truth: str) -> dict[str, float]:
    """Evaluate a single prediction. Returns per-query metrics."""
    em = official_em(prediction, ground_truth)
    f1, prec, recall = official_f1(prediction, ground_truth)
    return {"em": em, "f1": f1, "prec": prec, "recall": recall}


# ── CLI ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python eval_wrapper.py <prediction.json> <gold.json>")
        sys.exit(1)
    
    metrics = evaluate_from_files(sys.argv[1], sys.argv[2])
    print(f"Official Metrics (N={metrics['n']}, missing={metrics['missing']}):")
    print(f"  EM:        {metrics['em']:.4f} ({metrics['em']:.1%})")
    print(f"  F1:        {metrics['f1']:.4f} ({metrics['f1']:.1%})")
    print(f"  Precision: {metrics['prec']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(json.dumps(metrics))

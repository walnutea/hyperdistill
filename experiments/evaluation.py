import json
import re
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any


PROTOCOL_PATH = Path(__file__).resolve().parent / "eval_protocol.yaml"
DATASET_ALIASES = {
    "2wiki": "twiki",
    "twiki": "twiki",
    "hotpotqa": "hotpotqa",
    "musique": "musique",
}

WRAPPER_MODULES = {
    "hotpotqa": "experiments.official_eval.eval_wrapper",
    "twiki": "experiments.official_eval.eval_wrapper",
    "musique": "experiments.official_eval.musique_eval_wrapper",
}


def _parse_scalar(value: str) -> Any:
    if value == "":
        return ""
    if value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered == "null":
        return None
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if re.fullmatch(r"-?\d+\.\d+", value):
        return float(value)
    return value


def _next_significant(lines: list[str], start: int) -> tuple[int, str] | tuple[None, None]:
    for idx in range(start, len(lines)):
        stripped = lines[idx].strip()
        if stripped and not stripped.startswith("#"):
            return idx, lines[idx]
    return None, None


def _load_simple_yaml(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]

    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if stripped.startswith("- "):
            if not isinstance(parent, list):
                raise ValueError(f"Invalid YAML list item near line {idx + 1}")
            parent.append(_parse_scalar(stripped[2:].strip()))
            continue

        if ":" not in stripped:
            raise ValueError(f"Invalid YAML entry near line {idx + 1}")

        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()

        if value:
            parent[key] = _parse_scalar(value)
            continue

        next_idx, next_line = _next_significant(lines, idx + 1)
        if next_idx is None:
            container: Any = {}
        else:
            next_indent = len(next_line) - len(next_line.lstrip(" "))
            next_stripped = next_line.strip()
            if next_indent <= indent:
                container = {}
            elif next_stripped.startswith("- "):
                container = []
            else:
                container = {}

        parent[key] = container
        stack.append((indent, container))

    return root


@lru_cache(maxsize=1)
def load_eval_protocol() -> dict[str, Any]:
    text = PROTOCOL_PATH.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
    except ImportError:
        return _load_simple_yaml(text)
    return yaml.safe_load(text)


def get_generation_config() -> dict[str, Any]:
    return dict(load_eval_protocol().get("generation", {}))


def get_dataset_config(dataset: str | None) -> dict[str, Any]:
    if not dataset:
        return {}
    protocol = load_eval_protocol()
    key = DATASET_ALIASES.get(dataset, dataset)
    return dict(protocol.get("data", {}).get(key, {}))


def get_eval_backend(dataset: str | None):
    key = DATASET_ALIASES.get(dataset or "", dataset or "hotpotqa")
    module_name = WRAPPER_MODULES.get(key, WRAPPER_MODULES["hotpotqa"])
    return import_module(module_name)


def build_run_metadata(
    dataset: str | None = None,
    sample_count: int | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from my_config import API_PROVIDER, CONCURRENCY, EMB_BASE_URL, EMB_MODEL, LLM_BASE_URL, LLM_MODEL

    protocol = load_eval_protocol()
    generation = protocol.get("generation", {})
    evaluation = protocol.get("evaluation", {})
    dataset_cfg = get_dataset_config(dataset)

    metadata = {
        "dataset_name": dataset,
        "dataset_version": dataset_cfg.get("version"),
        "dev_test_split": "full_dev" if dataset_cfg.get("full_dev") else None,
        "sample_count": sample_count,
        "random_seed": generation.get("seed"),
        "temperature": generation.get("temperature"),
        "max_tokens": generation.get("max_tokens"),
        "retry_on_failure": generation.get("retry_on_failure"),
        "evaluation_script_version": evaluation.get("script"),
        "evaluation_wrapper": evaluation.get("wrapper"),
        "api_provider": API_PROVIDER,
        "model_name_and_version": LLM_MODEL,
        "model_base_url": LLM_BASE_URL,
        "embedding_model_and_version": EMB_MODEL,
        "embedding_base_url": EMB_BASE_URL,
        "configured_concurrency": CONCURRENCY,
    }
    if overrides:
        metadata.update(overrides)
    return metadata


def collect_predictions(
    results: list[dict[str, Any]],
    *,
    dataset: str | None = None,
    id_key: str = "query_id",
    prediction_key: str = "llm_answer",
    gold_key: str = "ground_truth_answer",
) -> tuple[dict[str, str], dict[str, Any]]:
    predictions: dict[str, str] = {}
    gold: dict[str, Any] = {}
    normalized_dataset = DATASET_ALIASES.get(dataset or "", dataset)

    for idx, result in enumerate(results):
        query_id = result.get(id_key) or f"query_{idx}"
        query_id = str(query_id)
        if normalized_dataset == "musique":
            gold[query_id] = {
                "answer": str(result.get(gold_key, "") or ""),
                "answer_aliases": list(result.get("answer_aliases", []) or []),
            }
        else:
            gold[query_id] = str(result.get(gold_key, "") or "")
        if "error" in result:
            predictions[query_id] = ""
        else:
            predictions[query_id] = str(result.get(prediction_key, "") or "")

    return predictions, gold


def extract_final_answer(text: str) -> str:
    return _extract_final_answer_impl(text, relax_refusal=False, trim_explanation=False)


def extract_final_answer_relaxed(text: str) -> str:
    return _extract_final_answer_impl(text, relax_refusal=True, trim_explanation=False)


def extract_final_answer_relaxed_normtrim(text: str) -> str:
    return _extract_final_answer_impl(text, relax_refusal=True, trim_explanation=True)


def _extract_final_answer_impl(
    text: str,
    *,
    relax_refusal: bool,
    trim_explanation: bool,
) -> str:
    if not text:
        return ""

    candidate = str(text).strip()
    candidate = re.sub(r"(?is)<think>.*?</think>", "", candidate).strip()

    if _is_pure_refusal(candidate):
        return "insufficient evidence"

    if relax_refusal:
        candidate = _strip_refusal_phrases(candidate)

    for pattern in [
        r"(?is)^answer[:\s-]*([^\n]+)",
        r"(?is)\bfinal answer[:\s-]*([^\n]+)",
        r"(?is)\bthe answer is[:\s-]*([^\n.]+)",
        r"(?is)\btherefore[:,]?\s+(?:the answer is\s+)?([^\n.]+)",
    ]:
        match = re.search(pattern, candidate)
        if match:
            candidate = match.group(1).strip()
            break

    candidate = candidate.split("\n\n")[0].strip()
    candidate = candidate.split("\n")[0].strip()
    candidate = re.sub(r"(?i)^\s*(?:[-*]\s*)?(?:answer|final answer)\s*[:：-]\s*", "", candidate).strip()
    candidate = re.sub(r"(?i)\s*\(?(e|r|s)\d+(?:\s*,\s*(e|r|s)\d+)*\)?\s*$", "", candidate).strip()
    candidate = re.sub(r"(?i)\s*(evidence used|confidence)[:：].*$", "", candidate).strip()
    candidate = re.sub(r"(?i)\s*(?:based on the evidence|from the evidence)[:,]?\s*", "", candidate).strip()

    if trim_explanation:
        candidate = _trim_explanatory_tail(candidate)

    candidate = candidate.strip(" \t\n\r\"'`")
    candidate = candidate.rstrip(".,;:!?")

    if not candidate:
        return ""

    if _is_pure_refusal(candidate):
        return "insufficient evidence"

    return candidate


def _is_pure_refusal(text: str) -> bool:
    lowered = re.sub(r"(?is)<think>.*?</think>", "", text or "").strip().lower()
    lowered = re.sub(r"\s+", " ", lowered)
    lowered = re.sub(r"[\"'`]", "", lowered)
    lowered = lowered.strip(" .,:;!-")
    if not lowered:
        return False

    stripped = _strip_refusal_phrases(lowered).strip(" .,:;!-")
    return not stripped


def _strip_refusal_phrases(text: str) -> str:
    candidate = str(text)
    refusal_patterns = [
        r"(?i)\binsufficient evidence\b",
        r"(?i)\bnot enough (?:usable )?(?:evidence|information)\b",
        r"(?i)\bthe evidence is insufficient\b",
        r"(?i)\bthere is insufficient evidence\b",
        r"(?i)\bi cannot determine\b",
        r"(?i)\bunable to determine\b",
        r"(?i)\bcannot be determined\b",
    ]
    for pattern in refusal_patterns:
        candidate = re.sub(pattern + r"[\s,:;.!-]*", "", candidate)
    return candidate.strip()


def _trim_explanatory_tail(text: str) -> str:
    candidate = text.strip()
    if len(candidate.split()) > 14:
        return candidate

    markers = [
        " because ",
        " since ",
        " as ",
        " due to ",
        " which ",
        " who ",
        " that ",
        " where ",
        " when ",
    ]
    lowered = candidate.lower()
    cut = None
    for marker in markers:
        idx = lowered.find(marker)
        if idx > 0:
            cut = idx if cut is None else min(cut, idx)
    if cut is not None:
        candidate = candidate[:cut].strip(" ,;:-")
    return candidate


def persist_official_outputs(
    results: list[dict[str, Any]],
    output_base: str | Path,
    *,
    label: str | None = None,
    metadata: dict[str, Any] | None = None,
    extra_metrics: dict[str, Any] | None = None,
    results_filename: str = "results_detail.json",
) -> dict[str, Any]:
    output_dir = Path(output_base)
    if label:
        output_dir = output_dir / label
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = (metadata or {}).get("dataset_name")
    backend = get_eval_backend(dataset)

    predictions, gold = collect_predictions(results, dataset=dataset)
    backend.save_predictions(predictions, str(output_dir / "predictions.json"))
    backend.save_gold(gold, str(output_dir / "gold.json"))

    if results_filename:
        with open(output_dir / results_filename, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, ensure_ascii=False)

    metrics = backend.evaluate_predictions(predictions, gold)
    payload = dict(metrics)
    if extra_metrics:
        payload.update(extra_metrics)
    payload["metadata"] = metadata or {}

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    return payload

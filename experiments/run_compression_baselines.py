"""
Compression baseline comparison for paper Table 4.

Compares three post-retrieval evidence packing strategies under the same
full-pipeline retrieval setup:
  - C0 raw_flatten: order-based truncation over raw retrieved evidence
  - C1 semantic_topk: semantic rerank of retrieved evidence, then plain prompt
  - C2 colbert_rerank: ColBERT-style late-interaction rerank, then plain prompt
  - C3 entrorag: path-aware distillation + structured prompt
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import argparse
import asyncio
import json
import re
import time
from typing import Any

import numpy as np

from hyperrag import HyperRAG, QueryParam
from hyperrag.distill import DistillConfig, DistilledEvidence
from hyperrag.utils import EmbeddingFunc
from hyperrag.prompt_formatter import format_baseline_prompt, format_structured_prompt
from experiments.evaluation import (
    build_run_metadata,
    extract_final_answer,
    persist_official_outputs,
)
from experiments.run_full_pipeline_sweep import (
    BUDGET_PROFILES,
    HYBRID_PROFILES,
    DATASET_PRESETS,
    compute_evidence_coverage,
    embedding_func,
    llm_model_func,
    load_queries,
    retrieve_evidence,
)
from hyperrag.query_decomposer import retrieve_with_decomposition
from my_config import CONCURRENCY, EMB_DIM, EMB_MODEL, LLM_MODEL

try:
    from llmlingua import PromptCompressor
except ImportError:
    PromptCompressor = None


_LLMLINGUA_FALLBACK_MODEL = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
_LLMLINGUA_COMPRESSORS: dict[str, Any] = {}
_TOKEN_EMBED_CACHE: dict[str, np.ndarray] = {}
_TOKEN_EMBED_LOCK = asyncio.Lock()
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")
_LIGHT_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
    "from", "has", "have", "in", "is", "it", "of", "on", "or", "that", "the",
    "to", "was", "were", "what", "when", "which", "who", "with",
}


def _llmlingua_model_has_local_weights(model_name: str) -> bool:
    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_name.replace('/', '--')}" / "snapshots"
    if not cache_root.exists():
        return False
    for snapshot_dir in cache_root.iterdir():
        if not snapshot_dir.is_dir():
            continue
        for filename in ("model.safetensors", "pytorch_model.bin"):
            if (snapshot_dir / filename).exists():
                return True
    return False


def _get_llmlingua_compressor(model_name: str):
    if PromptCompressor is None:
        raise RuntimeError("llmlingua is not installed in the current environment")

    requested = model_name
    effective_model = model_name
    if not _llmlingua_model_has_local_weights(effective_model) and effective_model != _LLMLINGUA_FALLBACK_MODEL:
        print(
            f"[llmlingua] local weights for {effective_model} are incomplete; "
            f"falling back to {_LLMLINGUA_FALLBACK_MODEL}"
        )
        effective_model = _LLMLINGUA_FALLBACK_MODEL

    if effective_model not in _LLMLINGUA_COMPRESSORS:
        try:
            _LLMLINGUA_COMPRESSORS[effective_model] = PromptCompressor(
                model_name=effective_model,
                device_map="cpu",
                use_llmlingua2=True,
            )
        except Exception as exc:
            if effective_model != _LLMLINGUA_FALLBACK_MODEL:
                print(
                    f"[llmlingua] failed to initialize {effective_model}: {exc}; "
                    f"retrying with {_LLMLINGUA_FALLBACK_MODEL}"
                )
                effective_model = _LLMLINGUA_FALLBACK_MODEL
                if effective_model not in _LLMLINGUA_COMPRESSORS:
                    _LLMLINGUA_COMPRESSORS[effective_model] = PromptCompressor(
                        model_name=effective_model,
                        device_map="cpu",
                        use_llmlingua2=True,
                    )
            else:
                raise

    compressor = _LLMLINGUA_COMPRESSORS[effective_model]
    setattr(compressor, "_codex_requested_model", requested)
    setattr(compressor, "_codex_effective_model", effective_model)
    return compressor


def _normalize_context_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        parts = [_normalize_context_text(item) for item in value]
        return " ".join(part for part in parts if part).strip()
    return str(value).strip()


def _flatten_plain_prompt(entities: list[dict], hyperedges: list[dict], text_units: list[dict], query: str) -> str:
    context_parts = []
    for e in entities:
        name = _normalize_context_text(e.get("entity_name", ""))
        desc = _normalize_context_text(e.get("description", ""))
        if name or desc:
            context_parts.append(f"{name}: {desc}" if desc else name)
    for h in hyperedges:
        src = _normalize_context_text(h.get("src_id", ""))
        tgt = _normalize_context_text(h.get("tgt_id", ""))
        desc = _normalize_context_text(h.get("description", ""))
        rel = f"{src} -> {tgt}".strip()
        if rel or desc:
            context_parts.append(f"{rel}: {desc}" if desc else rel)
    for t in text_units:
        content = _normalize_context_text(t.get("content", t.get("text", "")))
        if content:
            context_parts.append(content)
    return format_baseline_prompt(context_data="\n".join(context_parts), query=query)


def _flatten_context_parts(entities: list[dict], hyperedges: list[dict], text_units: list[dict]) -> list[str]:
    context_parts = []
    for e in entities:
        name = _normalize_context_text(e.get("entity_name", ""))
        desc = _normalize_context_text(e.get("description", ""))
        if name or desc:
            context_parts.append(f"{name}: {desc}" if desc else name)
    for h in hyperedges:
        src = _normalize_context_text(h.get("src_id", ""))
        tgt = _normalize_context_text(h.get("tgt_id", ""))
        desc = _normalize_context_text(h.get("description", ""))
        rel = f"{src} -> {tgt}".strip()
        if rel or desc:
            context_parts.append(f"{rel}: {desc}" if desc else rel)
    for t in text_units:
        content = _normalize_context_text(t.get("content", t.get("text", "")))
        if content:
            context_parts.append(content)
    return context_parts


def _estimate_prompt_tokens(prompt: str) -> int:
    return len(prompt.split())


def _tokenize_for_late_interaction(text: str, *, max_terms: int) -> list[str]:
    terms = []
    for term in _TOKEN_PATTERN.findall(text.lower()):
        if term in _LIGHT_STOPWORDS:
            continue
        terms.append(term)
        if len(terms) >= max_terms:
            break
    if terms:
        return terms
    # Fall back to the raw token stream if the stopword filter removes everything.
    return _TOKEN_PATTERN.findall(text.lower())[:max_terms]


def _clone_text_unit(text_unit: dict[str, Any], content: str | None = None) -> dict[str, Any]:
    cloned = dict(text_unit)
    if content is not None:
        if "content" in cloned:
            cloned["content"] = content
        else:
            cloned["text"] = content
    return cloned


def _trim_prompt_to_cap(
    variant: str,
    query: str,
    distilled: DistilledEvidence,
    prompt_token_cap: int,
) -> tuple[DistilledEvidence, str, bool]:
    if prompt_token_cap <= 0:
        raise ValueError("prompt_token_cap must be positive when trimming is enabled")

    def _build_prompt(text_units: list[dict[str, Any]]) -> str:
        if variant == "entrorag":
            return format_structured_prompt(
                entities=distilled.entities,
                hyperedges=distilled.hyperedges,
                text_units=text_units,
                query=query,
                entropy_paths=distilled.entropy_paths,
            )
        return _flatten_plain_prompt(
            distilled.entities,
            distilled.hyperedges,
            text_units,
            query,
        )

    text_units = [_clone_text_unit(t) for t in distilled.text_units]
    prompt = _build_prompt(text_units)
    if _estimate_prompt_tokens(prompt) <= prompt_token_cap:
        return distilled, prompt, False

    changed = False
    while len(text_units) > 1:
        changed = True
        text_units = text_units[:-1]
        prompt = _build_prompt(text_units)
        if _estimate_prompt_tokens(prompt) <= prompt_token_cap:
            trimmed = DistilledEvidence(
                entities=distilled.entities,
                hyperedges=distilled.hyperedges,
                text_units=text_units,
                metadata={**distilled.metadata, "prompt_token_cap": prompt_token_cap},
                entropy_paths=distilled.entropy_paths,
            )
            return trimmed, prompt, changed

    if text_units:
        original = text_units[0].get("content", text_units[0].get("text", ""))
        words = original.split()
        if words:
            lo, hi = 1, len(words)
            best_words = words[:1]
            while lo <= hi:
                mid = (lo + hi) // 2
                candidate = " ".join(words[:mid])
                candidate_units = [_clone_text_unit(text_units[0], candidate)]
                candidate_prompt = _build_prompt(candidate_units)
                if _estimate_prompt_tokens(candidate_prompt) <= prompt_token_cap:
                    best_words = words[:mid]
                    lo = mid + 1
                else:
                    hi = mid - 1
            text_units = [_clone_text_unit(text_units[0], " ".join(best_words))]
            prompt = _build_prompt(text_units)
            changed = True

    trimmed = DistilledEvidence(
        entities=distilled.entities,
        hyperedges=distilled.hyperedges,
        text_units=text_units,
        metadata={**distilled.metadata, "prompt_token_cap": prompt_token_cap},
        entropy_paths=distilled.entropy_paths,
    )
    return trimmed, prompt, changed


async def _compute_semantic_scores(query: str, entities: list[dict], text_units: list[dict]) -> tuple[dict[str, float], dict[str, float]]:
    entity_texts = []
    entity_keys = []
    for idx, entity in enumerate(entities):
        name = entity.get("entity_name", "")
        desc = entity.get("description", "")
        entity_texts.append(f"{name}: {desc}" if desc else name)
        entity_keys.append(f"entity::{idx}::{name}")

    text_texts = []
    text_keys = []
    for idx, text_unit in enumerate(text_units):
        content = text_unit.get("content", text_unit.get("text", ""))
        if not content:
            continue
        text_texts.append(content[:1200])
        text_keys.append(f"text::{idx}")

    all_texts = [query] + entity_texts + text_texts
    embeddings = await embedding_func(all_texts)
    query_emb = embeddings[0]
    q_norm = np.linalg.norm(query_emb)
    if q_norm == 0:
        return {}, {}

    entity_scores: dict[str, float] = {}
    text_scores: dict[str, float] = {}

    offset = 1
    for key in entity_keys:
        emb = embeddings[offset]
        offset += 1
        e_norm = np.linalg.norm(emb)
        score = float(np.dot(query_emb, emb) / (q_norm * e_norm)) if e_norm else 0.0
        entity_scores[key] = max(0.0, score)

    for key in text_keys:
        emb = embeddings[offset]
        offset += 1
        e_norm = np.linalg.norm(emb)
        score = float(np.dot(query_emb, emb) / (q_norm * e_norm)) if e_norm else 0.0
        text_scores[key] = max(0.0, score)

    return entity_scores, text_scores


async def _embed_terms(terms: list[str]) -> dict[str, np.ndarray]:
    unique_terms = [term for term in dict.fromkeys(terms) if term]
    missing = [term for term in unique_terms if term not in _TOKEN_EMBED_CACHE]
    if missing:
        async with _TOKEN_EMBED_LOCK:
            still_missing = [term for term in missing if term not in _TOKEN_EMBED_CACHE]
            if still_missing:
                embeddings = await embedding_func(still_missing)
                for term, emb in zip(still_missing, embeddings):
                    _TOKEN_EMBED_CACHE[term] = emb
    return {term: _TOKEN_EMBED_CACHE[term] for term in unique_terms if term in _TOKEN_EMBED_CACHE}


async def _compute_colbert_style_scores(
    query: str,
    item_texts: list[tuple[str, str]],
    *,
    query_max_terms: int = 12,
    item_max_terms: int = 64,
) -> dict[str, float]:
    query_terms = _tokenize_for_late_interaction(query, max_terms=query_max_terms)
    if not query_terms:
        return {key: 0.0 for key, _ in item_texts}

    tokenized_items: list[tuple[str, list[str]]] = []
    all_terms = list(query_terms)
    for key, text in item_texts:
        terms = _tokenize_for_late_interaction(text, max_terms=item_max_terms)
        tokenized_items.append((key, terms))
        all_terms.extend(terms)

    term_embeddings = await _embed_terms(all_terms)

    query_matrix = np.asarray([term_embeddings[term] for term in query_terms if term in term_embeddings], dtype=np.float32)
    if query_matrix.size == 0:
        return {key: 0.0 for key, _ in item_texts}
    query_norm = np.linalg.norm(query_matrix, axis=1, keepdims=True)
    query_matrix = query_matrix / np.clip(query_norm, 1e-12, None)

    scores: dict[str, float] = {}
    for key, terms in tokenized_items:
        if not terms:
            scores[key] = 0.0
            continue
        item_matrix = np.asarray([term_embeddings[term] for term in terms if term in term_embeddings], dtype=np.float32)
        if item_matrix.size == 0:
            scores[key] = 0.0
            continue
        item_norm = np.linalg.norm(item_matrix, axis=1, keepdims=True)
        item_matrix = item_matrix / np.clip(item_norm, 1e-12, None)
        sims = query_matrix @ item_matrix.T
        maxsim = np.max(sims, axis=1)
        scores[key] = float(np.mean(np.clip(maxsim, 0.0, None)))
    return scores


def _relationship_priority(hyperedge: dict, selected_entities: set[str]) -> tuple[int, float, float]:
    entity_set = hyperedge.get("entity_set", [])
    if isinstance(entity_set, str):
        try:
            import ast
            entity_set = list(ast.literal_eval(entity_set))
        except Exception:
            entity_set = [entity_set]
    overlap = len(set(entity_set) & selected_entities)
    return overlap, float(hyperedge.get("rank", 0)), float(hyperedge.get("weight", 0))


async def prepare_variant_evidence(
    query: str,
    raw_evidence: dict[str, Any],
    budget_cfg: dict[str, int],
    variant: str,
    llmlingua_target_tokens: int,
    llmlingua_model: str,
) -> DistilledEvidence:
    entities = list(raw_evidence.get("entities", []))
    hyperedges = list(raw_evidence.get("hyperedges", []))
    text_units = list(raw_evidence.get("text_units", []))

    if variant == "raw_flatten":
        return DistilledEvidence(
            entities=entities[: budget_cfg["max_entities"]],
            hyperedges=hyperedges[: budget_cfg["max_relationships"]],
            text_units=text_units[: budget_cfg["max_source_texts"]],
            metadata={"compression_method": "raw_flatten"},
            entropy_paths=[],
        )

    if variant == "semantic_topk":
        entity_scores, text_scores = await _compute_semantic_scores(query, entities, text_units)

        ranked_entities = []
        for idx, entity in enumerate(entities):
            key = f"entity::{idx}::{entity.get('entity_name', '')}"
            ranked_entities.append((entity_scores.get(key, 0.0), float(entity.get("rank", 0)), entity))
        ranked_entities.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen_entities = [item[2] for item in ranked_entities[: budget_cfg["max_entities"]]]
        chosen_entity_names = {entity.get("entity_name", "") for entity in chosen_entities}

        ranked_hyperedges = sorted(
            hyperedges,
            key=lambda h: _relationship_priority(h, chosen_entity_names),
            reverse=True,
        )
        chosen_hyperedges = ranked_hyperedges[: budget_cfg["max_relationships"]]

        ranked_texts = []
        text_index = 0
        for text_unit in text_units:
            content = text_unit.get("content", text_unit.get("text", ""))
            if not content:
                continue
            key = f"text::{text_index}"
            text_index += 1
            ranked_texts.append((text_scores.get(key, 0.0), len(content), text_unit))
        ranked_texts.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen_texts = [item[2] for item in ranked_texts[: budget_cfg["max_source_texts"]]]

        return DistilledEvidence(
            entities=chosen_entities,
            hyperedges=chosen_hyperedges,
            text_units=chosen_texts,
            metadata={"compression_method": "semantic_topk"},
            entropy_paths=[],
        )

    if variant == "colbert_rerank":
        entity_items = []
        for idx, entity in enumerate(entities):
            name = _normalize_context_text(entity.get("entity_name", ""))
            desc = _normalize_context_text(entity.get("description", ""))
            entity_items.append((f"entity::{idx}::{name}", f"{name}: {desc}" if desc else name))
        text_items = []
        for idx, text_unit in enumerate(text_units):
            content = _normalize_context_text(text_unit.get("content", text_unit.get("text", "")))
            text_items.append((f"text::{idx}", content[:1600]))

        entity_scores = await _compute_colbert_style_scores(query, entity_items, item_max_terms=24)
        text_scores = await _compute_colbert_style_scores(query, text_items, item_max_terms=96)

        ranked_entities = []
        for idx, entity in enumerate(entities):
            key = f"entity::{idx}::{entity.get('entity_name', '')}"
            ranked_entities.append((entity_scores.get(key, 0.0), float(entity.get("rank", 0)), entity))
        ranked_entities.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen_entities = [item[2] for item in ranked_entities[: budget_cfg["max_entities"]]]
        chosen_entity_names = {entity.get("entity_name", "") for entity in chosen_entities}

        ranked_hyperedges = sorted(
            hyperedges,
            key=lambda h: _relationship_priority(h, chosen_entity_names),
            reverse=True,
        )
        chosen_hyperedges = ranked_hyperedges[: budget_cfg["max_relationships"]]

        ranked_texts = []
        for idx, text_unit in enumerate(text_units):
            key = f"text::{idx}"
            content = _normalize_context_text(text_unit.get("content", text_unit.get("text", "")))
            ranked_texts.append((text_scores.get(key, 0.0), len(content), text_unit))
        ranked_texts.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen_texts = [item[2] for item in ranked_texts[: budget_cfg["max_source_texts"]]]

        return DistilledEvidence(
            entities=chosen_entities,
            hyperedges=chosen_hyperedges,
            text_units=chosen_texts,
            metadata={
                "compression_method": "colbert_rerank",
                "colbert_style": "token_maxsim_late_interaction",
                "token_embedding_model": EMB_MODEL,
            },
            entropy_paths=[],
        )

    if variant == "llmlingua":
        context_parts = _flatten_context_parts(entities, hyperedges, text_units)
        compressor = _get_llmlingua_compressor(llmlingua_model)
        compressed = compressor.compress_prompt_llmlingua2(
            context=context_parts,
            target_token=llmlingua_target_tokens,
            use_context_level_filter=True,
            use_token_level_filter=True,
        )
        compressed_prompt = compressed.get("compressed_prompt", "").strip()
        return DistilledEvidence(
            entities=[],
            hyperedges=[],
            text_units=[{"content": compressed_prompt}] if compressed_prompt else [],
            metadata={
                "compression_method": "llmlingua",
                "compressed_tokens": compressed.get("compressed_tokens"),
                "origin_tokens": compressed.get("origin_tokens"),
                "llmlingua_target_tokens": llmlingua_target_tokens,
                "llmlingua_model": getattr(compressor, "_codex_effective_model", llmlingua_model),
                "llmlingua_requested_model": getattr(compressor, "_codex_requested_model", llmlingua_model),
            },
            entropy_paths=[],
        )

    raise ValueError(f"Unsupported variant: {variant}")


async def run_single_query(
    rag: HyperRAG,
    query_record: dict[str, Any],
    param: QueryParam,
    budget_cfg: dict[str, int],
    hybrid_cfg: dict[str, Any],
    use_decompose: bool,
    variant: str,
    llmlingua_target_tokens: int,
    llmlingua_model: str,
    prompt_token_cap: int,
) -> dict[str, Any]:
    query = query_record["question"]
    ground_truth = query_record["answer"]
    t_start = time.time()

    async def _retrieve(rag_inst, q, p):
        return await retrieve_evidence(
            rag_inst,
            q,
            p,
            use_hybrid=hybrid_cfg["use_hybrid"],
            hybrid_top_k=hybrid_cfg["hybrid_top_k"],
        )

    if use_decompose:
        raw_evidence = await retrieve_with_decomposition(
            rag,
            query,
            param,
            llm_func=rag.llm_model_func,
            retrieve_func=_retrieve,
        )
        raw_evidence.pop("_sub_queries", None)
        raw_evidence.pop("_decomposed", None)
    else:
        raw_evidence = await _retrieve(rag, query, param)

    raw_ev_cov = compute_evidence_coverage(
        raw_evidence.get("entities", []),
        raw_evidence.get("text_units", []),
        ground_truth,
    )

    if variant == "entrorag":
        distill_config = DistillConfig(
            use_path_entropy=True,
            min_entity_rank=3.0,
            min_hyperedge_rank=2.0,
            top_k_hyperedges=budget_cfg["top_k_hyperedges"],
            max_entities=budget_cfg["max_entities"],
            max_relationships=budget_cfg["max_relationships"],
            max_source_texts=budget_cfg["max_source_texts"],
        )
        distilled = __import__("hyperrag.distill", fromlist=["distill_evidence"]).distill_evidence(
            raw_evidence,
            query,
            distill_config,
        )
        prompt = format_structured_prompt(
            entities=distilled.entities,
            hyperedges=distilled.hyperedges,
            text_units=distilled.text_units,
            query=query,
            entropy_paths=distilled.entropy_paths,
        )
    else:
        distilled = await prepare_variant_evidence(
            query,
            raw_evidence,
            budget_cfg,
            variant,
            llmlingua_target_tokens=llmlingua_target_tokens,
            llmlingua_model=llmlingua_model,
        )
        prompt = _flatten_plain_prompt(
            distilled.entities,
            distilled.hyperedges,
            distilled.text_units,
            query,
        )

    prompt_cap_applied = False
    if prompt_token_cap > 0:
        distilled, prompt, prompt_cap_applied = _trim_prompt_to_cap(
            variant,
            query,
            distilled,
            prompt_token_cap,
        )

    ev_cov = compute_evidence_coverage(
        [{"entity_name": e.get("entity_name", ""), "description": e.get("description", "")} for e in distilled.entities],
        [{"content": t.get("content", t.get("text", ""))} for t in distilled.text_units],
        ground_truth,
    )

    prompt_tokens = len(prompt.split())
    raw_answer = await rag.llm_model_func(prompt, max_tokens=512)
    answer = extract_final_answer(raw_answer)
    total_latency = time.time() - t_start

    return {
        "query_id": query_record["query_id"],
        "question": query,
        "ground_truth_answer": ground_truth,
        "llm_answer": answer,
        "prompt_tokens": prompt_tokens,
        "total_latency": total_latency,
        "compression_ratio": prompt_tokens / max(1, sum(len((t.get("content", t.get("text", "")) or "")) for t in raw_evidence.get("text_units", []))),
        "raw_evidence_coverage": raw_ev_cov,
        "evidence_coverage": ev_cov,
        "entity_count": len(distilled.entities),
        "source_count": len(distilled.text_units),
        "variant": variant,
        "prompt_cap_applied": prompt_cap_applied,
        "prompt_token_cap": prompt_token_cap,
    }


async def run_variant(
    rag: HyperRAG,
    queries: list[dict[str, Any]],
    dataset: str,
    budget_name: str,
    hybrid_name: str,
    use_decompose: bool,
    variant: str,
    output_dir: Path,
    concurrency: int,
    llmlingua_target_tokens: int,
    llmlingua_model: str,
    prompt_token_cap: int,
) -> dict[str, Any]:
    budget_cfg = BUDGET_PROFILES[budget_name]
    hybrid_cfg = HYBRID_PROFILES[hybrid_name]
    param = QueryParam(mode="hyper", top_k=10)
    semaphore = asyncio.Semaphore(concurrency)

    async def _wrapped(idx: int, query_record: dict[str, Any]):
        async with semaphore:
            q_short = query_record["question"][:60]
            prefix = f"[{variant} {idx}/{len(queries)}]"
            try:
                result = await run_single_query(
                    rag,
                    query_record,
                    param,
                    budget_cfg,
                    hybrid_cfg,
                    use_decompose,
                    variant,
                    llmlingua_target_tokens,
                    llmlingua_model,
                    prompt_token_cap,
                )
                print(f"{prefix} OK ({result['total_latency']:.1f}s) | {q_short}")
                return result
            except Exception as exc:
                print(f"{prefix} ERR: {exc} | {q_short}")
                return {
                    "error": str(exc),
                    "query_id": query_record["query_id"],
                    "question": query_record["question"],
                    "ground_truth_answer": query_record["answer"],
                }

    t0 = time.time()
    results = await asyncio.gather(*(_wrapped(i, q) for i, q in enumerate(queries, 1)))
    valid = [r for r in results if "error" not in r]

    return persist_official_outputs(
        results,
        output_dir,
        label=variant,
        metadata=build_run_metadata(
            dataset=dataset,
            sample_count=len(results),
            overrides={
                "model_name_and_version": LLM_MODEL,
                "embedding_model_and_version": EMB_MODEL,
                "configured_concurrency": concurrency,
                "retrieval_configuration": {
                    "mode": "hyper",
                    "budget": budget_name,
                    "budget_config": budget_cfg,
                    "hybrid": hybrid_name,
                    "hybrid_config": hybrid_cfg,
                    "decompose": use_decompose,
                    "compression_variant": variant,
                    "prompt_token_cap": prompt_token_cap,
                },
                "runs_per_config": 1,
            },
        ),
        extra_metrics={
            "queries_count": len(results),
            "n_valid": len(valid),
            "n_failed": len(results) - len(valid),
            "RawEv": (sum(r["raw_evidence_coverage"] for r in valid) / len(valid)) if valid else 0.0,
            "EvCov": (sum(r["evidence_coverage"] for r in valid) / len(valid)) if valid else 0.0,
            "Tokens": (sum(r["prompt_tokens"] for r in valid) / len(valid)) if valid else 0.0,
            "Compression": (sum(r["compression_ratio"] for r in valid) / len(valid)) if valid else 0.0,
            "Latency": (sum(r["total_latency"] for r in valid) / len(valid)) if valid else 0.0,
            "Entities": (sum(r["entity_count"] for r in valid) / len(valid)) if valid else 0.0,
            "Sources": (sum(r["source_count"] for r in valid) / len(valid)) if valid else 0.0,
            "PromptCapAppliedRate": (sum(1 for r in valid if r.get("prompt_cap_applied")) / len(valid)) if valid else 0.0,
            "wall_time": time.time() - t0,
        },
    )


async def main(args):
    preset = DATASET_PRESETS[args.dataset]
    queries_path = Path(args.queries or preset["queries"])
    queries = load_queries(str(queries_path))
    if args.start_index > 0:
        queries = queries[args.start_index :]
    if args.max_queries > 0:
        queries = queries[: args.max_queries]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rag = HyperRAG(
        working_dir=Path(args.graph_dir or preset["graph_dir"]),
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMB_DIM,
            max_token_size=8192,
            func=embedding_func,
        ),
    )

    print("=" * 80)
    print("COMPRESSION BASELINE COMPARISON")
    print(f"Dataset:      {args.dataset}")
    print(f"Budget:       {args.budget}")
    print(f"Hybrid:       {args.hybrid}")
    print(f"Decompose:    {'ON' if args.decompose else 'OFF'}")
    print(f"StartIndex:   {args.start_index}")
    print(f"Queries:      {len(queries)}")
    print(f"QueriesFile:  {queries_path}")
    print(f"Output:       {output_dir}")
    print("=" * 80)

    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    summary = {"config": {
        "dataset": args.dataset,
        "sample_count": len(queries),
        "budget": args.budget,
        "hybrid": args.hybrid,
        "decompose": args.decompose,
        "model_name_and_version": LLM_MODEL,
        "embedding_model_and_version": EMB_MODEL,
    }}

    for variant in variants:
        summary[variant] = await run_variant(
            rag=rag,
            queries=queries,
            dataset=args.dataset,
            budget_name=args.budget,
            hybrid_name=args.hybrid,
            use_decompose=args.decompose,
            variant=variant,
            output_dir=output_dir,
            concurrency=args.concurrency,
            llmlingua_target_tokens=args.llmlingua_target_tokens,
            llmlingua_model=args.llmlingua_model,
            prompt_token_cap=args.prompt_token_cap,
        )

    with open(output_dir / "comparison.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("=" * 80)
    for variant in variants:
        metrics = summary[variant]
        print(f"{variant:16s} EM={metrics['em']*100:5.2f}% F1={metrics['f1']*100:5.2f}%")
    print(f"Saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compression baseline comparison")
    parser.add_argument("--dataset", choices=["hotpotqa", "2wiki", "musique"], default="hotpotqa")
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--budget", choices=list(BUDGET_PROFILES.keys()), default="medium")
    parser.add_argument("--hybrid", choices=list(HYBRID_PROFILES.keys()), default="top10")
    parser.add_argument("--decompose", action="store_true", default=True)
    parser.add_argument("--max_queries", type=int, default=200)
    parser.add_argument("--queries", default=None)
    parser.add_argument("--graph_dir", default=None)
    parser.add_argument("--output_dir", default="benchmark/results_compression_baselines")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    parser.add_argument("--variants", default="raw_flatten,semantic_topk,entrorag")
    parser.add_argument("--llmlingua_target_tokens", type=int, default=2600)
    parser.add_argument("--llmlingua_model", default="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank")
    parser.add_argument("--prompt_token_cap", type=int, default=0)
    asyncio.run(main(parser.parse_args()))

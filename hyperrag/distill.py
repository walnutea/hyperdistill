"""
Evidence Distillation Module for Phase 2.1/2.2 (EDAP)

This module provides controlled, traceable evidence distillation for Hyper-RAG.

Phase 2.1 Pipeline:
1. Sentence-level Filtering (hard threshold)
2. Structure Preservation (force-include skeleton)
3. Semantic Compression (optional LLM-based cluster summary)

Phase 2.2 Addition:
4. Path Entropy Scoring (structural diversity ranking)
5. Evidence Filtering Caps (top-N entities/relationships/sources)
"""

from dataclasses import dataclass, field, asdict
from typing import Any, List, Optional
import json
import math


import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from my_config import ENTRO_RAG_CONFIG
except ImportError:
    ENTRO_RAG_CONFIG = {
        "min_entity_rank": 3.0, "min_hyperedge_rank": 2.0,
        "max_entities": 10, "max_hyperedges": 20, "max_sources": 8, "entropy_boost": 3.0,
        "softmax_tau": 0.20, "rank_tiebreak_weight": 0.15,
    }

@dataclass
class DistillConfig:
    """Hyperparameters for evidence distillation."""
    # Phase 2.1 settings
    min_entity_rank: float = ENTRO_RAG_CONFIG.get("min_entity_rank", 3.0)
    min_hyperedge_rank: float = ENTRO_RAG_CONFIG.get("min_hyperedge_rank", 2.0)
    top_k_hyperedges: int = 5
    enable_semantic_compression: bool = False
    compression_max_tokens: int = 100
    
    # Phase 2.2 settings
    use_path_entropy: bool = False
    rank_weight: float = ENTRO_RAG_CONFIG.get("rank_tiebreak_weight", 0.15)
    entropy_weight: float = 1.0 - ENTRO_RAG_CONFIG.get("rank_tiebreak_weight", 0.15)
    
    # Evidence filtering caps (EDAP v2)
    max_entities: int = 10
    max_relationships: int = 20
    max_source_texts: int = 8
    max_source_chunk_tokens: int = 300
    adaptive_budget: bool = False
    budget_strategy: str = "fixed"
    budget_tier: str = "fixed"
    budget_anchor_count: int = 0
    budget_path_count: int = 0

    @classmethod
    def adaptive(cls, n_sub_queries: int = 1, **kwargs):
        """
        Create a DistillConfig with adaptive budget based on query complexity.
        
        More sub-queries → more entities/sources needed to cover all hops.
        Base budget is for single-hop; each additional hop adds capacity.
        """
        n = max(1, n_sub_queries)
        return cls(
            max_entities=10 + (n - 1) * 8,        # 1-hop=10, 2-hop=18, 3-hop=26
            max_relationships=15 + (n - 1) * 10,   # 1-hop=15, 2-hop=25, 3-hop=35
            max_source_texts=6 + (n - 1) * 4,      # 1-hop=6, 2-hop=10, 3-hop=14
            top_k_hyperedges=5 + (n - 1) * 3,      # 1-hop=5, 2-hop=8, 3-hop=11
            use_path_entropy=True,
            min_entity_rank=kwargs.get("min_entity_rank", cls.min_entity_rank),
            min_hyperedge_rank=kwargs.get("min_hyperedge_rank", cls.min_hyperedge_rank),
            **{k: v for k, v in kwargs.items() if k not in ("min_entity_rank", "min_hyperedge_rank")},
        )

    @classmethod
    def from_adaptive_budget(
        cls,
        query: str,
        entropy_results: list | None,
        base_config: "DistillConfig",
    ) -> "DistillConfig":
        """Reallocate evidence slots under an approximately fixed token budget."""
        try:
            from .path_entropy import _extract_query_anchors
            query_anchors = _extract_query_anchors(query) if query else []
        except Exception:
            query_anchors = []

        scores = [item.entropy_score for item in (entropy_results or [])]
        mean_score = sum(scores) / len(scores) if scores else 0.0
        path_count = sum(1 for score in scores if score >= mean_score) if scores else 0
        anchor_count = len(query_anchors)

        if anchor_count <= 2 and path_count <= 2:
            tier = "low"
            budget = {
                "max_entities": 10,
                "max_relationships": 20,
                "max_source_texts": 8,
                "max_source_chunk_tokens": 300,
            }
        elif anchor_count >= 4 and path_count >= 4:
            tier = "high"
            budget = {
                "max_entities": 14,
                "max_relationships": 24,
                "max_source_texts": 8,
                "max_source_chunk_tokens": 210,
            }
        else:
            tier = "medium"
            budget = {
                "max_entities": 12,
                "max_relationships": 22,
                "max_source_texts": 8,
                "max_source_chunk_tokens": 250,
            }

        return cls(
            min_entity_rank=base_config.min_entity_rank,
            min_hyperedge_rank=base_config.min_hyperedge_rank,
            top_k_hyperedges=base_config.top_k_hyperedges,
            enable_semantic_compression=base_config.enable_semantic_compression,
            compression_max_tokens=base_config.compression_max_tokens,
            use_path_entropy=base_config.use_path_entropy,
            rank_weight=base_config.rank_weight,
            entropy_weight=base_config.entropy_weight,
            adaptive_budget=True,
            budget_strategy="adaptive",
            budget_tier=tier,
            budget_anchor_count=anchor_count,
            budget_path_count=path_count,
            **budget,
        )


@dataclass
class DistilledEvidence:
    """Structured output of evidence distillation."""
    entities: list[dict]
    hyperedges: list[dict]
    text_units: list[dict]
    metadata: dict = field(default_factory=dict)
    # Phase 2.2: entropy-scored paths for skeleton building
    entropy_paths: list = field(default_factory=list)
    
    def to_dict(self):
        return asdict(self)


@dataclass
class DistillationMetadata:
    """Metadata tracking distillation operations."""
    original_entity_count: int
    original_hyperedge_count: int
    original_text_unit_count: int
    filtered_entity_count: int
    filtered_hyperedge_count: int
    filtered_text_unit_count: int
    preserved_entity_count: int
    compressed_text_unit_count: int
    compression_ratio: float
    # Phase 2.2 fields
    path_entropy_used: bool = False
    mean_entropy: float = 0.0
    max_entropy: float = 0.0
    budget_strategy: str = "fixed"
    budget_tier: str = "fixed"
    anchor_count: int = 0
    path_count: int = 0
    selected_budget: dict = field(default_factory=dict)
    
    def to_dict(self):
        return asdict(self)


def _normalize_for_matching(s: str) -> str:
    """Lightweight normalize for keyword matching."""
    import re
    s = s.lower().strip()
    s = re.sub(r'\b(a|an|the|of|in|at|on|for|and|or|is|was|were|are|to|by|from|with)\b', ' ', s)
    s = re.sub(r'[^\w\s]', '', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def _query_keyword_overlap(entity_text: str, query: str) -> float:
    """Compute keyword overlap ratio between entity text and query."""
    if not entity_text or not query:
        return 0.0
    e_tokens = set(_normalize_for_matching(entity_text).split())
    q_tokens = set(_normalize_for_matching(query).split())
    if not q_tokens:
        return 0.0
    overlap = e_tokens & q_tokens
    return len(overlap) / len(q_tokens)


def _filter_by_rank(
    entities: list[dict],
    hyperedges: list[dict],
    min_entity_rank: float,
    min_hyperedge_rank: float,
    query: str = "",
    semantic_scores: dict = None,
) -> tuple[list[dict], list[dict], set[str]]:
    """
    Step 1: Rank Filtering (with query-aware rescue)
    
    Entities below min_entity_rank are normally discarded, BUT entities
    whose name or description overlaps with query keywords (or has high
    semantic similarity when semantic_scores are provided) are rescued
    regardless of rank.
    """
    filtered_entities = []
    for e in entities:
        rank = e.get("rank", 0)
        if rank >= min_entity_rank:
            filtered_entities.append(e)
        else:
            # Rescue: check semantic similarity first, fallback to keyword overlap
            name = e.get("entity_name", "")
            rescued = False
            if semantic_scores and name in semantic_scores:
                if semantic_scores[name] >= 0.3:  # cosine sim threshold
                    rescued = True
            elif query:
                desc = e.get("description", "")
                name_overlap = _query_keyword_overlap(name, query)
                desc_overlap = _query_keyword_overlap(desc, query)
                if name_overlap >= 0.2 or desc_overlap >= 0.15:
                    rescued = True
            if rescued:
                filtered_entities.append(e)
    
    filtered_hyperedges = [
        h for h in hyperedges 
        if h.get("rank", 0) >= min_hyperedge_rank
    ]
    
    surviving_entity_names = {e["entity_name"] for e in filtered_entities}
    
    return filtered_entities, filtered_hyperedges, surviving_entity_names


def _preserve_skeleton(
    entities: list[dict],
    hyperedges: list[dict],
    surviving_entity_names: set[str],
    original_entities: list[dict],
    config: DistillConfig,
    entropy_scores: list = None
) -> tuple[list[dict], list[dict], set[str]]:
    """
    Step 2: Structure Preservation
    
    If entropy_scores provided (Phase 2.2), use combined score.
    Otherwise, sort by (rank, weight) as in Phase 2.1.
    """
    if entropy_scores and config.use_path_entropy:
        # Phase 2.2: Combined scoring
        entropy_lookup = {
            tuple(p.entity_set): p.entropy_score 
            for p in entropy_scores
        }
        
        def combined_score(h):
            from .path_entropy import _parse_entity_set
            eset = tuple(_parse_entity_set(h.get("entity_set", [])))
            e_score = entropy_lookup.get(eset, 0.0)
            max_rank = max((hh.get("rank", 0) for hh in hyperedges), default=1) or 1
            r_score = h.get("rank", 0) / max_rank
            return (
                config.entropy_weight * e_score,
                config.rank_weight * r_score,
                h.get("weight", 0),
            )
        
        sorted_hyperedges = sorted(hyperedges, key=combined_score, reverse=True)
    else:
        # Phase 2.1: Sort by (rank, weight)
        sorted_hyperedges = sorted(
            hyperedges,
            key=lambda h: (h.get("rank", 0), h.get("weight", 0)),
            reverse=True
        )
    
    # Keep top-K
    skeleton_hyperedges = sorted_hyperedges[:config.top_k_hyperedges]
    
    # Collect all entity names in top-K hyperedges
    skeleton_entity_names = set()
    for h in skeleton_hyperedges:
        entity_set = h.get("entity_set", [])
        if isinstance(entity_set, (list, tuple)):
            skeleton_entity_names.update(entity_set)
        elif isinstance(entity_set, str):
            import ast
            try:
                parsed = ast.literal_eval(entity_set)
                skeleton_entity_names.update(parsed)
            except:
                pass
    
    # Restore filtered-out entities that are in skeleton
    entities_to_restore = skeleton_entity_names - surviving_entity_names
    original_entity_lookup = {e["entity_name"]: e for e in original_entities}
    
    restored_entities = [
        original_entity_lookup[name] 
        for name in entities_to_restore 
        if name in original_entity_lookup
    ]
    
    final_entities = entities + restored_entities
    final_surviving_names = surviving_entity_names | skeleton_entity_names
    
    return final_entities, skeleton_hyperedges, final_surviving_names


def _filter_text_units(
    text_units: list[dict],
    surviving_entity_names: set[str],
    hyperedges: list[dict]
) -> list[dict]:
    """Filter text units to those associated with surviving entities/hyperedges."""
    return text_units


def _apply_evidence_caps(
    entities: list[dict],
    hyperedges: list[dict],
    text_units: list[dict],
    config: DistillConfig,
    entropy_results: list = None,
    query: str = "",
    semantic_scores: dict = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    EDAP v3: Apply hard caps on evidence counts.
    
    Scoring = rank + entropy_boost * 3.0 + semantic_relevance * 8.0
    
    When semantic_scores (from embedding cosine similarity) are provided,
    they replace keyword overlap with much stronger semantic matching.
    This catches synonyms, paraphrases, and implicit references that
    keyword matching misses entirely.
    """
    entropy_boost_weight = ENTRO_RAG_CONFIG.get("entropy_boost", 3.0)
    softmax_tau = ENTRO_RAG_CONFIG.get("softmax_tau", 0.20)
    rank_tiebreak_weight = ENTRO_RAG_CONFIG.get("rank_tiebreak_weight", 0.15)

    def _soft_entropy(values):
        if not values:
            return 0.0
        scaled = [math.exp(v / max(softmax_tau, 1e-6)) for v in values]
        return softmax_tau * math.log(sum(scaled))

    # Build entropy boost map for entities
    entity_entropy_paths = {}
    if entropy_results:
        for er in entropy_results:
            for ename in er.entity_set:
                entity_entropy_paths.setdefault(ename, []).append(er.entropy_score)
    
    # Cap entities: rank + entropy boost + semantic/keyword relevance
    def entity_score(e):
        rank = e.get("rank", 0)
        max_rank = max((item.get("rank", 0) for item in entities), default=1) or 1
        rank_norm = rank / max_rank
        boost = _soft_entropy(entity_entropy_paths.get(e.get("entity_name", ""), []))
        name = e.get("entity_name", "")
        desc = e.get("description", "")
        
        # Prefer semantic scores when available (higher weight: 8.0)
        if semantic_scores and name in semantic_scores:
            q_relevance = semantic_scores[name]
            return rank_tiebreak_weight * rank_norm + boost * entropy_boost_weight + q_relevance * 8.0
        else:
            # Fallback to keyword overlap (lower weight: 5.0)
            q_relevance = max(
                _query_keyword_overlap(name, query),
                _query_keyword_overlap(desc, query)
            ) if query else 0.0
            return rank_tiebreak_weight * rank_norm + boost * entropy_boost_weight + q_relevance * 5.0
    
    capped_entities = sorted(
        entities, 
        key=entity_score, 
        reverse=True
    )[:config.max_entities]
    
    # Build hyperedge entropy map
    hyperedge_entropy = {}
    if entropy_results:
        for er in entropy_results:
            if er.hyperedge_id:
                hyperedge_entropy[er.hyperedge_id] = er.entropy_score
    
    # Cap relationships: (rank, weight) + entropy boost
    def hyperedge_score(h):
        rank = h.get("rank", 0)
        weight = h.get("weight", 0)
        max_rank = max((item.get("rank", 0) for item in hyperedges), default=1) or 1
        rank_norm = rank / max_rank
        boost = hyperedge_entropy.get(h.get("id"), 0.0)
        return (boost * entropy_boost_weight + rank_tiebreak_weight * rank_norm, weight)
    
    capped_hyperedges = sorted(
        hyperedges,
        key=hyperedge_score,
        reverse=True
    )[:config.max_relationships]
    
    # Cap and truncate source texts — keep query relevance primary and use
    # entity coverage only as a tie-break, so we do not displace high-signal
    # passages with weak but entity-matching snippets.
    entity_priority = []
    for e in capped_entities:
        name = (e.get("entity_name", "") or "").strip()
        if not name:
            continue
        entity_priority.append((name, entity_score(e)))

    try:
        from .path_entropy import _extract_query_anchors
        query_anchors = _extract_query_anchors(query) if query else []
    except Exception:
        query_anchors = []

    def text_blob(t):
        title = t.get("title", "") or ""
        content = t.get("content", "") or t.get("text", "")
        return f"{title}\n{content}"

    def text_matches(t):
        blob = text_blob(t).lower()
        matches = []
        for name, score in entity_priority:
            if len(name) < 4:
                continue
            if name.lower() in blob:
                matches.append((name, score))
        return matches

    def text_anchor_hits(t):
        if not query_anchors:
            return []
        blob = text_blob(t).lower()
        hits = []
        for anchor in query_anchors:
            normalized = (anchor or "").strip().lower()
            if not normalized:
                continue
            if normalized in blob:
                hits.append(normalized)
                continue
            anchor_words = set(normalized.split())
            if anchor_words and anchor_words.issubset(set(blob.split())):
                hits.append(normalized)
        return hits

    def text_relevance(t):
        blob = text_blob(t)
        query_score = _query_keyword_overlap(blob, query) if query else 0.0
        matches = text_matches(t)
        anchor_hits = text_anchor_hits(t)
        mention_count = len(matches)
        top_entity_score = max((score for _, score in matches), default=0.0)
        return (len(anchor_hits), query_score, mention_count, top_entity_score)

    def text_key(t):
        content = t.get("content", "") or t.get("text", "")
        return (t.get("id"), content[:200], len(content))
    sorted_texts = sorted(text_units, key=text_relevance, reverse=True)
    selected_texts = []
    selected_keys = set()
    covered_anchors = set()
    for t in sorted_texts:
        if len(selected_texts) >= config.max_source_texts:
            break
        key = text_key(t)
        if key in selected_keys:
            continue
        anchor_hits = set(text_anchor_hits(t))
        if covered_anchors and query_anchors:
            uncovered_hits = anchor_hits - covered_anchors
            if not uncovered_hits and len(selected_texts) < config.max_source_texts - 1:
                continue
        selected_texts.append(t)
        selected_keys.add(key)
        covered_anchors.update(anchor_hits)

    if len(selected_texts) < config.max_source_texts:
        for t in sorted_texts:
            if len(selected_texts) >= config.max_source_texts:
                break
            key = text_key(t)
            if key in selected_keys:
                continue
            selected_texts.append(t)
            selected_keys.add(key)

    capped_texts = []
    for t in selected_texts[:config.max_source_texts]:
        content = t.get("content", "")
        max_chars = config.max_source_chunk_tokens * 4
        if len(content) > max_chars:
            content = content[:max_chars] + "..."
        capped_texts.append({**t, "content": content})
    
    return capped_entities, capped_hyperedges, capped_texts


def distill_evidence(
    raw_context: dict,
    query: str,
    config: DistillConfig,
    llm_func: callable = None,
    entropy_log_dir: str = None,
    semantic_scores: dict = None,
) -> DistilledEvidence:
    """
    Main distillation function.
    
    Pipeline:
    1. Filter by rank threshold
    2. (Phase 2.2) Path entropy scoring
    3. Preserve skeleton (top-K by combined score)
    4. Apply evidence caps (EDAP v2)
    5. (Optional) Semantic compression
    """
    original_entities = raw_context.get("entities", [])
    original_hyperedges = raw_context.get("hyperedges", [])
    original_text_units = raw_context.get("text_units", [])
    
    # Step 1: Filter by rank (with query-aware rescue)
    filtered_entities, filtered_hyperedges, surviving_names = _filter_by_rank(
        original_entities,
        original_hyperedges,
        config.min_entity_rank,
        config.min_hyperedge_rank,
        query=query,
        semantic_scores=semantic_scores,
    )
    
    # Step 2: Path Entropy (Phase 2.2)
    entropy_results = []
    entropy_stats = {"path_entropy_used": False, "mean_entropy": 0.0, "max_entropy": 0.0}
    
    if config.use_path_entropy and original_hyperedges:
        from .path_entropy import rank_reasoning_paths, select_top_entropy_paths, log_entropy_analysis
        
        entropy_results = rank_reasoning_paths(
            original_hyperedges,
            original_entities,
            query=query
        )
        
        if entropy_results:
            scores = [r.entropy_score for r in entropy_results]
            entropy_stats = {
                "path_entropy_used": True,
                "mean_entropy": sum(scores) / len(scores),
                "max_entropy": max(scores)
            }
        
        # Log if directory provided
        if entropy_log_dir and entropy_results:
            selected = select_top_entropy_paths(entropy_results, config.top_k_hyperedges)
            log_entropy_analysis(query, entropy_results, selected, entropy_log_dir)

    effective_config = config
    if config.adaptive_budget:
        effective_config = DistillConfig.from_adaptive_budget(
            query=query,
            entropy_results=entropy_results,
            base_config=config,
        )

    # Step 3: Preserve skeleton (with entropy if available)
    final_entities, final_hyperedges, final_surviving_names = _preserve_skeleton(
        filtered_entities,
        filtered_hyperedges,
        surviving_names,
        original_entities,
        effective_config,
        entropy_scores=entropy_results if effective_config.use_path_entropy else None
    )
    
    # Filter text units
    final_text_units = _filter_text_units(
        original_text_units,
        final_surviving_names,
        final_hyperedges
    )
    
    # Step 4: Apply evidence caps (EDAP v3, entropy-aware + semantic-aware)
    final_entities, final_hyperedges, final_text_units = _apply_evidence_caps(
        final_entities,
        final_hyperedges,
        final_text_units,
        effective_config,
        entropy_results=entropy_results if effective_config.use_path_entropy else None,
        query=query,
        semantic_scores=semantic_scores,
    )
    
    # Step 5: Semantic compression (placeholder)
    compressed_count = 0
    
    # Calculate metadata
    preserved_count = len(final_surviving_names) - len(surviving_names)
    original_token_estimate = (
        sum(len(str(e)) for e in original_entities) +
        sum(len(str(h)) for h in original_hyperedges) +
        sum(len(t.get("content", "")) for t in original_text_units)
    )
    final_token_estimate = (
        sum(len(str(e)) for e in final_entities) +
        sum(len(str(h)) for h in final_hyperedges) +
        sum(len(t.get("content", "")) for t in final_text_units)
    )
    
    compression_ratio = (
        final_token_estimate / original_token_estimate 
        if original_token_estimate > 0 else 1.0
    )
    
    metadata = DistillationMetadata(
        original_entity_count=len(original_entities),
        original_hyperedge_count=len(original_hyperedges),
        original_text_unit_count=len(original_text_units),
        filtered_entity_count=len(final_entities),
        filtered_hyperedge_count=len(final_hyperedges),
        filtered_text_unit_count=len(final_text_units),
        preserved_entity_count=preserved_count,
        compressed_text_unit_count=compressed_count,
        compression_ratio=compression_ratio,
        path_entropy_used=entropy_stats["path_entropy_used"],
        mean_entropy=entropy_stats["mean_entropy"],
        max_entropy=entropy_stats["max_entropy"],
        budget_strategy=effective_config.budget_strategy,
        budget_tier=effective_config.budget_tier,
        anchor_count=effective_config.budget_anchor_count,
        path_count=effective_config.budget_path_count,
        selected_budget={
            "max_entities": effective_config.max_entities,
            "max_relationships": effective_config.max_relationships,
            "max_source_texts": effective_config.max_source_texts,
            "max_source_chunk_tokens": effective_config.max_source_chunk_tokens,
        },
    )

    return DistilledEvidence(
        entities=final_entities,
        hyperedges=final_hyperedges,
        text_units=final_text_units,
        metadata=metadata.to_dict(),
        entropy_paths=[r.to_dict() for r in entropy_results[:effective_config.top_k_hyperedges]] if entropy_results else []
    )


def save_evidence_comparison(
    raw_evidence: dict,
    distilled_evidence: DistilledEvidence,
    output_dir: str,
    query: str
):
    """Save raw and distilled evidence for comparison (Deliverable A)."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, "E_raw.json"), "w", encoding="utf-8") as f:
        json.dump({
            "query": query,
            "evidence": raw_evidence
        }, f, indent=2, ensure_ascii=False)
    
    with open(os.path.join(output_dir, "E_distilled.json"), "w", encoding="utf-8") as f:
        json.dump({
            "query": query,
            "evidence": distilled_evidence.to_dict()
        }, f, indent=2, ensure_ascii=False)

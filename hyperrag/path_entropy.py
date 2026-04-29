"""
Path Entropy Module for Phase 2.2 (v3 — Anchor + Bridge Aware)

v2 still suffered from a rank-feedback loop:
  - connectivity reused entity rank
  - distillation projected path entropy back onto entities with a max boost
This could promote generic high-rank hubs while suppressing bridge nodes.

v3 changes the scoring target:
  H(P|Q) = w1 * lexical_relevance
         + w2 * anchor_coverage
         + w3 * bridge_centrality
         + w4 * diversity

Where:
  - lexical_relevance: weak lexical grounding to the query
  - anchor_coverage: how many query anchors the path touches
  - bridge_centrality: whether the non-anchor entities are multi-path connectors
  - diversity: very light tiebreaker only
"""

import json
import math
import os
import re
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional


import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from my_config import ENTRO_RAG_CONFIG
except ImportError:
    ENTRO_RAG_CONFIG = {
        "query_relevance_weight": 0.30,
        "anchor_coverage_weight": 0.45,
        "bridge_centrality_weight": 0.20,
        "entity_diversity_weight": 0.05,
    }

@dataclass
class PathEntropyConfig:
    """Configuration for path entropy computation."""
    query_relevance_weight: float = ENTRO_RAG_CONFIG.get("query_relevance_weight", 0.30)
    anchor_coverage_weight: float = ENTRO_RAG_CONFIG.get("anchor_coverage_weight", 0.45)
    bridge_centrality_weight: float = ENTRO_RAG_CONFIG.get("bridge_centrality_weight", 0.20)
    entity_diversity_weight: float = ENTRO_RAG_CONFIG.get("entity_diversity_weight", 0.05)


@dataclass
class PathEntropyResult:
    """Entropy scoring result for a single hyperedge/path."""
    hyperedge_id: Any
    entity_set: list
    keywords: str
    entropy_score: float
    query_relevance: float
    anchor_coverage: float
    bridge_centrality: float
    entity_diversity: float
    connectivity_score: float
    
    def to_dict(self):
        return asdict(self)


def _parse_entity_set(entity_set) -> list:
    """Normalize entity_set to a list of strings."""
    if isinstance(entity_set, (list, tuple)):
        return list(entity_set)
    elif isinstance(entity_set, str):
        import ast
        try:
            parsed = ast.literal_eval(entity_set)
            return list(parsed)
        except:
            return [entity_set]
    return [str(entity_set)]


def _normalize_text(text: str) -> set:
    """Lowercase, remove punct, split into word set."""
    text = re.sub(r'[^\w\s]', ' ', text.lower())
    return set(text.split())


def _normalize_phrase(text: str) -> str:
    return " ".join(sorted(_normalize_text(text)))


def _extract_query_anchors(query: str) -> List[str]:
    """Extract lexical anchors from the query, prioritizing named-entity spans."""
    anchors = set()
    for match in re.findall(r"['\"]([^'\"]{3,})['\"]", query):
        phrase = match.strip()
        if phrase:
            anchors.add(phrase)

    pattern = (
        r"\b(?:[A-Z][\w'.-]*|[A-Z][a-z]+)"
        r"(?:\s+(?:[A-Z][\w'.-]*|[A-Z][a-z]+|of|the|du|de|and|by|at|in|on)){0,6}"
    )
    for match in re.finditer(pattern, query):
        phrase = match.group(0).strip(" ?.,;:!()[]{}")
        if len(phrase) >= 4:
            anchors.add(phrase)

    if not anchors:
        tokens = [tok for tok in _normalize_text(query) if len(tok) >= 5]
        anchors.update(tokens[:4])
    return sorted(anchors, key=lambda item: (-len(item), item.lower()))


def _compute_query_relevance(
    hyperedge_entities: list,
    keywords: str,
    description: str,
    query_words: set
) -> float:
    """
    Query relevance: word overlap between query and path content.
    Combines entity names, keywords, and description.
    Higher = more query-relevant path.
    """
    if not query_words:
        return 0.0
    
    # Collect all words from this path
    path_words = set()
    for ename in hyperedge_entities:
        path_words.update(_normalize_text(ename))
    path_words.update(_normalize_text(keywords))
    path_words.update(_normalize_text(description))
    
    # Remove stopwords
    stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'of', 'in', 'to', 'and', 'or', 'for', 'on', 'at', 'by', 'with'}
    path_words -= stopwords
    query_clean = query_words - stopwords
    
    if not query_clean:
        return 0.0
    
    overlap = len(path_words & query_clean)
    return min(overlap / len(query_clean), 1.0)


def _compute_anchor_coverage(
    hyperedge_entities: list,
    keywords: str,
    description: str,
    query_anchors: List[str],
) -> float:
    """Coverage over extracted query anchors; this is the main multi-hop signal."""
    if not query_anchors:
        return 0.0

    searchable = " ".join(hyperedge_entities + [keywords, description]).lower()
    matched = 0
    for anchor in query_anchors:
        normalized = anchor.lower().strip()
        if not normalized:
            continue
        if normalized in searchable:
            matched += 1
            continue
        anchor_words = _normalize_text(normalized)
        if anchor_words and anchor_words.issubset(_normalize_text(searchable)):
            matched += 1
    return min(matched / len(query_anchors), 1.0)


def _compute_entity_diversity(
    hyperedge_entities: list,
    entities_lookup: Dict[str, dict]
) -> float:
    """Entity type diversity: ratio of unique types in this path vs total entities in path."""
    if not hyperedge_entities:
        return 0.0
    
    path_types = set()
    for ename in hyperedge_entities:
        edata = entities_lookup.get(ename, {})
        etype = edata.get("entity_type", "UNKNOWN")
        if etype:
            path_types.add(etype.split("|")[0].strip().upper())
    
    return math.sqrt(len(path_types) / len(hyperedge_entities))


def _compute_bridge_centrality(
    hyperedge_entities: list,
    query_anchors: List[str],
    global_stats: dict,
) -> float:
    """
    Reward non-anchor entities that behave like bridges, i.e. they appear in
    multiple candidate paths and can connect otherwise separate query anchors.
    """
    incidence = global_stats.get("entity_incidence", {})
    max_incidence = global_stats.get("max_entity_incidence", 1)
    if max_incidence <= 1:
        return 0.0

    anchor_terms = {anchor.lower() for anchor in query_anchors}
    scores = []
    for ename in hyperedge_entities:
        name = ename.lower()
        is_anchor = any(anchor in name or name in anchor for anchor in anchor_terms)
        if is_anchor:
            continue
        count = incidence.get(ename, 1)
        if count <= 1:
            continue
        scores.append((count - 1) / (max_incidence - 1))

    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def compute_path_entropy(
    hyperedge: dict,
    entities_lookup: Dict[str, dict],
    global_stats: dict,
    query_words: set,
    config: PathEntropyConfig = None
) -> PathEntropyResult:
    """
    Compute query-aware path entropy for a single hyperedge.
    """
    if config is None:
        config = PathEntropyConfig()
    
    entity_set = _parse_entity_set(hyperedge.get("entity_set", []))
    keywords = hyperedge.get("keywords", "")
    description = hyperedge.get("description", "")
    
    # Query relevance (NEW — core component)
    q_relevance = _compute_query_relevance(
        entity_set, keywords, description, query_words
    )

    anchor_coverage = _compute_anchor_coverage(
        entity_set, keywords, description, global_stats.get("query_anchors", [])
    )
    
    # Entity diversity
    entity_div = _compute_entity_diversity(
        entity_set,
        entities_lookup
    )
    
    bridge_centrality = _compute_bridge_centrality(
        entity_set,
        global_stats.get("query_anchors", []),
        global_stats,
    )

    # Backward-compatible alias for existing logs/UI.
    connectivity = bridge_centrality

    entropy = (
        config.query_relevance_weight * q_relevance +
        config.anchor_coverage_weight * anchor_coverage +
        config.bridge_centrality_weight * bridge_centrality +
        config.entity_diversity_weight * entity_div
    )
    
    return PathEntropyResult(
        hyperedge_id=hyperedge.get("id"),
        entity_set=entity_set,
        keywords=keywords,
        entropy_score=entropy,
        query_relevance=q_relevance,
        anchor_coverage=anchor_coverage,
        bridge_centrality=bridge_centrality,
        entity_diversity=entity_div,
        connectivity_score=connectivity
    )


def rank_reasoning_paths(
    hyperedges: List[dict],
    entities: List[dict],
    query: str = "",
    config: PathEntropyConfig = None
) -> List[PathEntropyResult]:
    """
    Score and rank all hyperedges by query-aware path entropy.
    
    Args:
        hyperedges: List of hyperedge dicts
        entities: List of entity dicts
        query: The user query (needed for relevance scoring)
        config: Entropy weight configuration
    
    Returns:
        List of PathEntropyResult, sorted by entropy_score descending
    """
    if not hyperedges:
        return []
    
    # Parse query into words
    query_words = _normalize_text(query) if query else set()
    query_anchors = _extract_query_anchors(query) if query else []
    
    # Build entity lookup
    entities_lookup = {}
    for e in entities:
        name = e.get("entity_name", "")
        if name:
            entities_lookup[name] = e
    
    entity_incidence = {}
    for hyperedge in hyperedges:
        for ename in _parse_entity_set(hyperedge.get("entity_set", [])):
            entity_incidence[ename] = entity_incidence.get(ename, 0) + 1

    global_stats = {
        "query_anchors": query_anchors,
        "entity_incidence": entity_incidence,
        "max_entity_incidence": max(entity_incidence.values(), default=1),
    }
    
    # Score each hyperedge
    results = [
        compute_path_entropy(h, entities_lookup, global_stats, query_words, config)
        for h in hyperedges
    ]
    
    # Sort by entropy descending
    results.sort(key=lambda r: r.entropy_score, reverse=True)
    
    return results


def select_top_entropy_paths(
    scored_paths: List[PathEntropyResult],
    top_k: int = 5
) -> List[PathEntropyResult]:
    """Select top-K paths by entropy score."""
    return scored_paths[:top_k]


def log_entropy_analysis(
    query: str,
    scored_paths: List[PathEntropyResult],
    selected_paths: List[PathEntropyResult],
    output_dir: str
):
    """Save entropy analysis logs."""
    os.makedirs(output_dir, exist_ok=True)
    
    if scored_paths:
        scores = [p.entropy_score for p in scored_paths]
        relevances = [p.query_relevance for p in scored_paths]
        stats = {
            "mean_entropy": sum(scores) / len(scores),
            "max_entropy": max(scores),
            "min_entropy": min(scores),
            "mean_relevance": sum(relevances) / len(relevances),
            "max_relevance": max(relevances),
            "total_paths": len(scored_paths),
            "selected_count": len(selected_paths)
        }
    else:
        stats = {"mean_entropy": 0, "max_entropy": 0, "min_entropy": 0,
                 "mean_relevance": 0, "max_relevance": 0,
                 "total_paths": 0, "selected_count": 0}
    
    log_data = {
        "query": query,
        "entropy_statistics": stats,
        "path_entropy_scores": [p.to_dict() for p in scored_paths],
        "selected_paths": [p.to_dict() for p in selected_paths]
    }
    
    log_file = os.path.join(output_dir, "entropy_log.json")
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)
    
    return stats

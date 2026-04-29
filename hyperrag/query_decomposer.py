"""
Query Decomposition for Multi-hop Retrieval

Decomposes complex multi-hop questions into 2-3 simpler sub-queries,
retrieves evidence for each independently, and merges results with
deduplication.

Example:
    Original: "In what year was the university where Sergei Tokarev
               was a professor founded?"
    Decomposed:
      Sub-Q1: "Where was Sergei Tokarev a professor?"
      Sub-Q2: "When was Moscow State University founded?"
"""

import json
import logging
from typing import Any, Callable, Dict, List

logger = logging.getLogger(__name__)

# ── Prompt ────────────────────────────────────────────────────────

DECOMPOSE_PROMPT = """You are a question decomposition assistant.

Given a complex multi-hop question, break it down into 2-3 simple sub-questions.
Each sub-question should:
- Be independently answerable
- Target a single fact or entity
- Together cover all information needed to answer the original question

Question: {query}

Respond ONLY with a JSON object in this exact format. 
DO NOT include any thinking process, reasoning steps, or <think> tags. 
Directly output the JSON:
{{"sub_queries": ["sub-question 1", "sub-question 2"]}}"""


# ── Core Functions ────────────────────────────────────────────────

async def decompose_query(
    query: str,
    llm_func: Callable,
) -> List[str]:
    """
    Use LLM to decompose a multi-hop query into sub-queries.

    Args:
        query: The original multi-hop question.
        llm_func: Async LLM function with signature (prompt, **kwargs) -> str.

    Returns:
        List of sub-queries (1-3 items). Falls back to [query] on failure.
    """
    prompt = DECOMPOSE_PROMPT.format(query=query)

    try:
        # Increase max_tokens for reasoning models (thinking can be long)
        result = await llm_func(prompt, max_tokens=1000)
        
        # Extract json object robustly (skips <think> blocks and markdown code fences)
        start_idx = result.find('{')
        end_idx = result.rfind('}')
        if start_idx != -1 and end_idx != -1:
            result = result[start_idx:end_idx+1]
        else:
            logger.warning("No JSON structure found in LLM response")
            return [query]
        
        data = json.loads(result)

        sub_queries = data.get("sub_queries", [])

        # Validate: must be a non-empty list of strings, max 3
        if (
            isinstance(sub_queries, list)
            and len(sub_queries) >= 1
            and all(isinstance(q, str) and q.strip() for q in sub_queries)
        ):
            sub_queries = [q.strip() for q in sub_queries[:3]]
            logger.info(
                f"Decomposed query into {len(sub_queries)} sub-queries: {sub_queries}"
            )
            return sub_queries

        logger.warning(f"Invalid sub_queries format, falling back to original query")
        return [query]

    except (json.JSONDecodeError, Exception) as e:
        logger.warning(f"Query decomposition failed ({e}), using original query")
        return [query]


def merge_evidence(
    base: Dict[str, Any],
    new: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Merge two evidence dicts, deduplicating by key fields.

    Each evidence dict has keys: entities, hyperedges, text_units.
    Deduplication strategy:
      - entities: by entity_name (case-insensitive)
      - hyperedges: by (src_id, tgt_id) tuple
      - text_units: by content hash (first 200 chars)

    Args:
        base: Accumulated evidence (mutated in place and returned).
        new: New evidence to merge in.

    Returns:
        The merged evidence dict (same object as base).
    """
    # Merge entities — deduplicate by entity_name
    seen_entities = {
        e.get("entity_name", "").lower()
        for e in base.get("entities", [])
    }
    for entity in new.get("entities", []):
        name = entity.get("entity_name", "").lower()
        if name and name not in seen_entities:
            base.setdefault("entities", []).append(entity)
            seen_entities.add(name)

    # Merge hyperedges — deduplicate by (entity_set/id_set, description)
    # Note: operate.py uses "entity_set" (from entity context) or "id_set"
    # (from relation context) as the hyperedge identifier, not src_id/tgt_id.
    def _edge_key(e):
        id_part = e.get("entity_set") or e.get("id_set") or ""
        # entity_set/id_set can be tuple or list — normalize to string
        if isinstance(id_part, (list, tuple)):
            id_part = str(tuple(sorted(str(x) for x in id_part)))
        desc = e.get("description", "")
        return (str(id_part), desc[:100])

    seen_edges = {_edge_key(e) for e in base.get("hyperedges", [])}
    for edge in new.get("hyperedges", []):
        key = _edge_key(edge)
        if key[0] and key not in seen_edges:
            base.setdefault("hyperedges", []).append(edge)
            seen_edges.add(key)

    # Merge text_units — deduplicate by content prefix
    seen_texts = set()
    for t in base.get("text_units", []):
        content = t.get("text", t.get("content", ""))
        seen_texts.add(content[:200])
    for t in new.get("text_units", []):
        content = t.get("text", t.get("content", ""))
        prefix = content[:200]
        if prefix and prefix not in seen_texts:
            base.setdefault("text_units", []).append(t)
            seen_texts.add(prefix)

    return base


async def retrieve_with_decomposition(
    rag,
    query: str,
    param,
    llm_func: Callable,
    retrieve_func: Callable,
) -> Dict[str, Any]:
    """
    Decompose a query, retrieve evidence for each sub-query, merge results.

    Args:
        rag: HyperRAG instance.
        query: Original multi-hop question.
        param: QueryParam for retrieval.
        llm_func: Async LLM function for decomposition.
        retrieve_func: The retrieve_evidence function from experiment script.

    Returns:
        Dict with keys:
          - entities, hyperedges, text_units: merged evidence
          - _sub_queries: list of sub-queries used
          - _decomposed: True if decomposition was applied
    """
    sub_queries = await decompose_query(query, llm_func)
    decomposed = len(sub_queries) > 1

    # Always include original query in retrieval for safety
    all_queries = sub_queries if decomposed else [query]

    merged = {"entities": [], "hyperedges": [], "text_units": []}

    for sq in all_queries:
        evidence = await retrieve_func(rag, sq, param)
        merge_evidence(merged, evidence)

    # Also retrieve with original query if we decomposed (ensures baseline recall)
    if decomposed and query not in all_queries:
        evidence = await retrieve_func(rag, query, param)
        merge_evidence(merged, evidence)

    merged["_sub_queries"] = sub_queries
    merged["_decomposed"] = decomposed

    logger.info(
        f"Retrieval complete: {len(sub_queries)} sub-queries → "
        f"{len(merged['entities'])} entities, "
        f"{len(merged['hyperedges'])} edges, "
        f"{len(merged['text_units'])} text_units"
    )

    return merged

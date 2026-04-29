"""
Prompt formatting utilities for EDAP v2 (Phase 2.1 + 2.2)

EDAP v2 improvements:
- JSON-structured reasoning skeleton
- YAML evidence format (more compact)
- Evidence citation rules
- Self-check verification block
- Source chunk standardization
"""

import os
import json
from typing import Dict, List, Optional


def load_prompt_template(template_name: str) -> str:
    """Load a prompt template from the prompts directory."""
    template_path = os.path.join(
        os.path.dirname(__file__), 
        "prompts", 
        f"{template_name}.txt"
    )
    with open(template_path, "r", encoding="utf-8") as f:
        return f.read()


def format_baseline_prompt(
    context_data: str,
    query: str,
    response_max_length: int = 300
) -> str:
    """Format the original Hyper-RAG baseline prompt."""
    template = load_prompt_template("baseline_prompt")
    return template.format(
        context_data=context_data,
        query=query,
        response_max_length=response_max_length
    )


def format_structured_prompt(
    entities: List[Dict],
    hyperedges: List[Dict],
    text_units: List[Dict],
    query: str,
    global_summary: str = "",
    entropy_paths: List[Dict] = None,
    template_name: str = "structured_prompt",
) -> str:
    """
    Format the 4-block structured prompt for EDAP v2.
    
    Args:
        entities: List of entity dicts
        hyperedges: List of hyperedge dicts
        text_units: List of text unit dicts
        query: User query
        global_summary: Optional global context summary
        entropy_paths: Optional list of entropy-scored paths (Phase 2.2)
        template_name: Prompt template basename, e.g. structured_prompt or
            structured_prompt_light
    """
    template = load_prompt_template(template_name)
    
    # Build reasoning skeleton (use entropy paths if available)
    reasoning_skeleton = _build_reasoning_skeleton(
        entities, hyperedges, entropy_paths=entropy_paths
    )
    
    # Format evidence as YAML (EDAP v2)
    evidence_yaml = _format_evidence_yaml(entities, hyperedges, text_units)
    
    if not global_summary:
        global_summary = _generate_minimal_summary(entities, hyperedges)
    
    return template.format(
        query=query,
        global_summary=global_summary,
        reasoning_skeleton=reasoning_skeleton,
        evidence_yaml=evidence_yaml
    )


def _build_reasoning_skeleton(
    entities: List[Dict],
    hyperedges: List[Dict],
    entropy_paths: List[Dict] = None
) -> str:
    """
    Build the REASONING SKELETON as a JSON graph structure.
    
    Phase 2.2: If entropy_paths provided, use highest-entropy paths.
    Phase 2.1 fallback: Use top-5 hyperedges by rank.
    """
    # Select source of paths
    if entropy_paths:
        # Phase 2.2: Use entropy-scored paths
        source_paths = entropy_paths[:5]
        path_hyperedges = []
        for ep in source_paths:
            path_hyperedges.append({
                "entity_set": ep.get("entity_set", []),
                "keywords": ep.get("keywords", ""),
                "entropy_score": ep.get("entropy_score", 0.0)
            })
    else:
        # Phase 2.1 fallback: top-5 by rank
        path_hyperedges = []
        for h in hyperedges[:5]:
            path_hyperedges.append({
                "entity_set": _parse_entity_set(h.get("entity_set", [])),
                "keywords": h.get("keywords", ""),
            })
    
    # Build JSON graph steps
    steps = []
    for i, ph in enumerate(path_hyperedges):
        entity_set = ph.get("entity_set", [])
        if isinstance(entity_set, str):
            entity_set = _parse_entity_set(entity_set)
        
        keywords = ph.get("keywords", "")
        
        if len(entity_set) == 2:
            steps.append({
                "step": i + 1,
                "from": entity_set[0],
                "relation": keywords,
                "to": entity_set[1]
            })
        elif len(entity_set) > 2:
            # For N-ary hyperedges, create chain
            for j in range(len(entity_set) - 1):
                steps.append({
                    "step": i + 1,
                    "from": entity_set[j],
                    "relation": keywords,
                    "to": entity_set[j + 1]
                })
    
    if not steps:
        return "No reasoning paths found."
    
    # Format as readable JSON
    return json.dumps({"reasoning_steps": steps}, indent=2, ensure_ascii=False)


def _parse_entity_set(entity_set) -> list:
    """Normalize entity_set to a list of strings."""
    if isinstance(entity_set, (list, tuple)):
        return list(entity_set)
    elif isinstance(entity_set, str):
        import ast
        try:
            return list(ast.literal_eval(entity_set))
        except:
            return [entity_set]
    return [str(entity_set)]


def _format_evidence_yaml(
    entities: List[Dict],
    hyperedges: List[Dict],
    text_units: List[Dict]
) -> str:
    """
    Format evidence as YAML (EDAP v2).
    More compact than CSV, better LLM comprehension.
    """
    lines = []
    
    # Entities
    lines.append("entities:")
    for e in entities:
        eid = e.get("id", "")
        lines.append(f"  - id: E{eid}")
        lines.append(f"    name: {e.get('entity_name', '')}")
        lines.append(f"    type: {e.get('entity_type', 'UNKNOWN')}")
        desc = e.get("description", "")
        if desc:
            # Truncate long descriptions
            desc = desc[:200].replace("\n", " ")
            lines.append(f"    description: \"{desc}\"")
        lines.append(f"    rank: {e.get('rank', 0)}")
    
    lines.append("")
    
    # Relationships
    lines.append("relationships:")
    for h in hyperedges:
        hid = h.get("id", "")
        lines.append(f"  - id: R{hid}")
        entity_set = h.get("entity_set", [])
        if isinstance(entity_set, (list, tuple)):
            lines.append(f"    entities: [{', '.join(str(x) for x in entity_set)}]")
        else:
            lines.append(f"    entities: {entity_set}")
        desc = h.get("description", "")
        if desc:
            desc = desc[:200].replace("\n", " ")
            lines.append(f"    description: \"{desc}\"")
        kw = h.get("keywords", "")
        if kw:
            lines.append(f"    keywords: \"{kw}\"")
        lines.append(f"    weight: {h.get('weight', 0)}")
        lines.append(f"    rank: {h.get('rank', 0)}")
    
    lines.append("")
    
    # Sources
    lines.append("sources:")
    for t in text_units:
        tid = t.get("id", "")
        lines.append(f"  - id: S{tid}")
        content = t.get("content", "")
        # Truncate to ~300 tokens (~1200 chars)
        if len(content) > 1200:
            content = content[:1200] + "..."
        content = content.replace("\n", " ").replace('"', "'")
        lines.append(f"    text: \"{content}\"")
    
    return "\n".join(lines)


def _generate_minimal_summary(
    entities: List[Dict],
    hyperedges: List[Dict]
) -> str:
    """Generate a minimal global summary if none provided."""
    entity_count = len(entities)
    hyperedge_count = len(hyperedges)
    
    if entity_count == 0:
        return "No relevant entities found."
    
    top_entities = [e.get("entity_name", "") for e in entities[:3]]
    
    return (
        f"The context involves {entity_count} entities and {hyperedge_count} relationships. "
        f"Key entities include: {', '.join(top_entities)}."
    )

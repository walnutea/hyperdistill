import argparse
import json
from pathlib import Path


def _safe_load_json(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        return {"__error__": str(exc)}


def _count_store_entries(path: Path) -> int | None:
    obj = _safe_load_json(path)
    if obj is None or "__error__" in obj:
        return None
    if isinstance(obj, dict):
        return len(obj)
    if isinstance(obj, list):
        return len(obj)
    return None


def _count_vdb_entries(path: Path) -> int | None:
    obj = _safe_load_json(path)
    if obj is None or "__error__" in obj:
        return None
    if isinstance(obj, dict) and isinstance(obj.get("data"), list):
        return len(obj["data"])
    return None


def summarize_build(build_dir: Path) -> dict:
    checkpoint_path = build_dir / "build_checkpoint.json"
    llm_cache_path = build_dir / "kv_store_llm_response_cache.json"
    full_docs_path = build_dir / "kv_store_full_docs.json"
    text_chunks_path = build_dir / "kv_store_text_chunks.json"
    entities_vdb_path = build_dir / "vdb_entities.json"
    relationships_vdb_path = build_dir / "vdb_relationships.json"
    chunks_vdb_path = build_dir / "vdb_chunks.json"
    hypergraph_path = build_dir / "hypergraph_chunk_entity_relation.hgdb"

    checkpoint = _safe_load_json(checkpoint_path)

    summary = {
        "build_dir": str(build_dir),
        "checkpoint_exists": checkpoint_path.exists(),
        "checkpoint": checkpoint if isinstance(checkpoint, dict) and "__error__" not in checkpoint else None,
        "llm_cache_entries": _count_store_entries(llm_cache_path),
        "full_docs": _count_store_entries(full_docs_path),
        "text_chunks": _count_store_entries(text_chunks_path),
        "vdb_entities": _count_vdb_entries(entities_vdb_path),
        "vdb_relationships": _count_vdb_entries(relationships_vdb_path),
        "vdb_chunks": _count_vdb_entries(chunks_vdb_path),
        "hypergraph_exists": hypergraph_path.exists(),
        "hypergraph_bytes": hypergraph_path.stat().st_size if hypergraph_path.exists() else 0,
    }

    if isinstance(checkpoint, dict) and "__error__" not in checkpoint:
        total = checkpoint.get("total_docs") or 0
        completed = checkpoint.get("completed_docs") or 0
        summary["completion_ratio"] = (completed / total) if total else None
    else:
        summary["completion_ratio"] = None

    return summary


def main():
    parser = argparse.ArgumentParser(description="Inspect HyperRAG build directory health.")
    parser.add_argument("--build_dir", required=True)
    args = parser.parse_args()

    summary = summarize_build(Path(args.build_dir))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

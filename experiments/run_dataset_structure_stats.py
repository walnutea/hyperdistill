#!/usr/bin/env python3
"""
Aggregate paper-facing structural statistics for the local Hyper-RAG graphs.

The reported connectivity metrics use an entity projection:
  - each pairwise relation contributes one undirected edge
  - each higher-order hyperedge is clique-expanded

This keeps the definitions reproducible and easy to explain in the paper/report.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
import statistics
from itertools import combinations
from pathlib import Path

import networkx as nx


DATASETS = {
    "hotpotqa": {
        "graph_dir": "data/hotpotqa_distractor_hypergraph",
        "label": "HotpotQA distractor (local 300-query setup)",
    },
    "2wiki": {
        "graph_dir": "data/2wiki_hypergraph",
        "label": "2WikiMultiHopQA (local 500-query setup)",
    },
}


def _split_sources(raw: str) -> list[str]:
    return [item for item in raw.split("<SEP>") if item]


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, max(0, int(q * (len(sorted_values) - 1))))
    return float(sorted_values[index])


def load_hgdb(graph_dir: Path) -> dict:
    with open(graph_dir / "hypergraph_chunk_entity_relation.hgdb", "rb") as handle:
        return pickle.load(handle)


def build_projection(edge_keys) -> nx.Graph:
    graph = nx.Graph()
    for edge_key in edge_keys:
        members = list(dict.fromkeys(edge_key if isinstance(edge_key, tuple) else (edge_key,)))
        graph.add_nodes_from(members)
        for left, right in combinations(members, 2):
            graph.add_edge(left, right)
    return graph


def compute_stats(dataset: str, graph_dir: Path, sample_seed: int, sample_nodes: int) -> dict:
    payload = load_hgdb(graph_dir)
    vertices = payload["v_data"]
    edge_map = payload["e_data"]

    entity_count = len(vertices)
    pair_edges = [edge for edge in edge_map if isinstance(edge, tuple) and len(edge) == 2]
    hyperedges = [edge for edge in edge_map if isinstance(edge, tuple) and len(edge) > 2]

    chunk_counts = []
    for record in vertices.values():
        chunk_counts.append(len(_split_sources(record.get("source_id", ""))))

    hyperedge_sizes = sorted(len(edge) for edge in hyperedges)

    projection = build_projection(edge_map.keys())
    projection.add_nodes_from(vertices.keys())
    components = list(nx.connected_components(projection))
    giant = projection.subgraph(max(components, key=len)).copy() if components else projection.copy()

    bridges = list(nx.bridges(giant))
    random.seed(sample_seed)
    sampled = random.sample(list(giant.nodes()), min(sample_nodes, giant.number_of_nodes())) if giant.number_of_nodes() else []
    sample_graph = giant.subgraph(sampled).copy()
    if sample_graph.number_of_nodes() and not nx.is_connected(sample_graph):
        sample_graph = sample_graph.subgraph(max(nx.connected_components(sample_graph), key=len)).copy()

    return {
        "dataset": dataset,
        "dataset_label": DATASETS[dataset]["label"],
        "graph_dir": str(graph_dir),
        "entity_count": entity_count,
        "pair_relation_count": len(pair_edges),
        "hyperedge_count": len(hyperedges),
        "mean_hyperedge_size": statistics.mean(hyperedge_sizes) if hyperedge_sizes else 0.0,
        "median_hyperedge_size": statistics.median(hyperedge_sizes) if hyperedge_sizes else 0.0,
        "max_hyperedge_size": max(hyperedge_sizes) if hyperedge_sizes else 0,
        "avg_chunks_per_entity": statistics.mean(chunk_counts) if chunk_counts else 0.0,
        "median_chunks_per_entity": statistics.median(chunk_counts) if chunk_counts else 0.0,
        "p95_chunks_per_entity": _quantile(sorted(chunk_counts), 0.95),
        "projection_edge_count": projection.number_of_edges(),
        "component_count": len(components),
        "largest_component_nodes": giant.number_of_nodes(),
        "largest_component_ratio": (
            giant.number_of_nodes() / projection.number_of_nodes() if projection.number_of_nodes() else 0.0
        ),
        "bridge_ratio_gcc": len(bridges) / giant.number_of_edges() if giant.number_of_edges() else 0.0,
        "avg_shortest_path_len_sample": (
            nx.average_shortest_path_length(sample_graph) if sample_graph.number_of_nodes() > 1 else 0.0
        ),
        "path_sample_nodes": sample_graph.number_of_nodes(),
        "metric_notes": {
            "projection": "Clique-expanded entity projection over pairwise relations and higher-order hyperedges.",
            "bridge_ratio_gcc": "Fraction of projection edges in the largest connected component that are graph bridges.",
            "avg_shortest_path_len_sample": (
                "Average shortest path length on a seeded sample-induced subgraph from the largest connected component."
            ),
        },
    }


def write_outputs(rows: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "dataset_structure_stats.json", "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)

    csv_fields = [
        "dataset",
        "dataset_label",
        "graph_dir",
        "entity_count",
        "pair_relation_count",
        "hyperedge_count",
        "mean_hyperedge_size",
        "median_hyperedge_size",
        "max_hyperedge_size",
        "avg_chunks_per_entity",
        "median_chunks_per_entity",
        "p95_chunks_per_entity",
        "projection_edge_count",
        "component_count",
        "largest_component_nodes",
        "largest_component_ratio",
        "bridge_ratio_gcc",
        "avg_shortest_path_len_sample",
        "path_sample_nodes",
    ]
    with open(output_dir / "dataset_structure_stats.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in csv_fields})

    md_lines = [
        "# Dataset Structure Stats",
        "",
        "Operational definitions:",
        "- `projection_edge_count`: pairwise relations plus clique-expanded higher-order hyperedges.",
        "- `bridge_ratio_gcc`: graph-bridge fraction in the largest connected component.",
        "- `avg_shortest_path_len_sample`: seeded sample path length, used as a stable proxy instead of full all-pairs shortest paths.",
        "",
        "| dataset | entities | pair_relations | hyperedges | mean_hyperedge_size | components | gcc_ratio | bridge_ratio | avg_path_len_sample |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        md_lines.append(
            "| {dataset} | {entity_count} | {pair_relation_count} | {hyperedge_count} | {mean_hyperedge_size:.2f} | "
            "{component_count} | {largest_component_ratio:.4f} | {bridge_ratio_gcc:.4f} | {avg_shortest_path_len_sample:.4f} |".format(
                **row
            )
        )

    with open(output_dir / "dataset_structure_stats.md", "w", encoding="utf-8") as handle:
        handle.write("\n".join(md_lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute paper-facing dataset structure statistics.")
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=sorted(DATASETS))
    parser.add_argument("--output_dir", default="reports/dataset_structure_stats")
    parser.add_argument("--sample_seed", type=int, default=23)
    parser.add_argument("--sample_nodes", type=int, default=1000)
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        graph_dir = Path(DATASETS[dataset]["graph_dir"])
        rows.append(compute_stats(dataset, graph_dir, args.sample_seed, args.sample_nodes))

    write_outputs(rows, Path(args.output_dir))


if __name__ == "__main__":
    main()

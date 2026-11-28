"""Construction du graphe networkx à partir du résultat d'extraction.

Nœuds `Function` et arêtes `calls`. Le poids d'une arête est le nombre de sites
d'appel (A peut appeler B à plusieurs endroits).
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from .extract_python import ExtractionResult, extract_repo


def build_graph(result: ExtractionResult) -> nx.DiGraph:
    graph = nx.DiGraph()
    for func in result.functions:
        graph.add_node(
            func.id,
            kind="Function",
            file=func.file,
            qualname=func.qualname,
            lineno=func.lineno,
            end_lineno=func.end_lineno,
            n_lines=func.end_lineno - func.lineno + 1,
            is_async=func.is_async,
            is_method=func.is_method,
            n_calls=len(func.calls),
            unresolved_calls=result.unresolved.get(func.id, 0),
        )
    for (caller, callee), count in sorted(result.edges.items()):
        graph.add_edge(caller, callee, kind="calls", weight=count)

    # Statistiques globales, utiles pour juger la qualité de la résolution
    n_calls = sum(len(f.calls) for f in result.functions)
    n_unresolved = sum(result.unresolved.values())
    graph.graph.update(
        n_files=len(result.modules),
        n_skipped_files=len(result.skipped_files),
        n_call_sites=n_calls,
        n_unresolved_call_sites=n_unresolved,
    )
    return graph


def graph_from_repo(repo_root: str | Path) -> nx.DiGraph:
    return build_graph(extract_repo(repo_root))


def write_graphml(graph: nx.DiGraph, path: str | Path) -> None:
    """Export GraphML (lisible par Gephi, yEd, networkx…)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, path)

"""Construction du graphe hétérogène du dépôt (networkx).

Nœuds : Function, File, Asset, Dependency (attribut `kind`).
Arêtes : calls, contains, imports, references. C'est un MultiDiGraph dont la
clé d'arête est son type : une même paire de nœuds peut porter plusieurs
relations. Le découpage (type source, relation, type cible) correspondra
directement aux types d'arêtes de `HeteroData` (étape 4).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import networkx as nx

from .extract_python import ExtractionResult, extract_repo
from .files import RepoFile, scan_repo
from .references import Reference, find_references


def build_graph(files: list[RepoFile], result: ExtractionResult,
                references: list[Reference]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()

    # --- Fichiers (File / Asset) -------------------------------------------
    skipped = set(result.skipped_files)
    for f in files:
        attrs = dict(kind=f.kind, path=f.path, size=f.size, entropy=f.entropy,
                     language=f.language, magic=f.magic, is_test=f.is_test)
        if not f.is_binary:
            attrs["n_lines"] = f.n_lines
        if f.language == "python":
            attrs["parse_error"] = f.path in skipped
            attrs["unresolved_calls"] = result.unresolved.get(f.path, 0)
        graph.add_node(f.path, **attrs)

    # --- Fonctions + contains ----------------------------------------------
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
        if func.file in graph:
            graph.add_edge(func.file, func.id, key="contains", kind="contains")

    # --- Dépendances externes ----------------------------------------------
    for dep_id, is_stdlib in sorted(result.dependencies.items()):
        graph.add_node(dep_id, kind="Dependency", name=dep_id[len("dep::"):],
                       is_stdlib=is_stdlib)

    # --- calls (fonction ou fichier → fonction) ------------------------------
    for (caller, callee), count in sorted(result.edges.items()):
        graph.add_edge(caller, callee, key="calls", kind="calls", weight=count)

    # --- imports (fichier → fichier ou dépendance) ---------------------------
    for (src, dst), (count, lineno) in sorted(result.imports.items()):
        graph.add_edge(src, dst, key="imports", kind="imports", weight=count,
                       lineno=lineno)

    # --- references (fonction ou fichier → fichier ou asset) -----------------
    for ref in references:
        if graph.has_edge(ref.source, ref.target, "references"):
            graph.edges[ref.source, ref.target, "references"]["weight"] += 1
        else:
            graph.add_edge(ref.source, ref.target, key="references", kind="references",
                           weight=1, match=ref.match, lineno=ref.lineno)

    graph.graph.update(
        n_python_files=len(result.modules),
        n_skipped_files=len(result.skipped_files),
        n_call_sites=sum(len(f.calls) for f in result.functions)
        + sum(len(m.module_calls) for m in result.modules),
        n_unresolved_call_sites=sum(result.unresolved.values()),
        n_unresolved_imports=result.unresolved_imports,
    )
    return graph


def graph_from_repo(repo_root: str | Path) -> nx.MultiDiGraph:
    files = scan_repo(repo_root)
    result = extract_repo(repo_root)
    references = find_references(result, [f.path for f in files])
    return build_graph(files, result, references)


def count_by_kind(graph: nx.MultiDiGraph) -> tuple[Counter, Counter]:
    nodes = Counter(d["kind"] for _, d in graph.nodes(data=True))
    edges = Counter(k for _, _, k in graph.edges(keys=True))
    return nodes, edges


def subgraph_of_kinds(graph: nx.MultiDiGraph, kinds: set[str]) -> nx.MultiDiGraph:
    """Sous-graphe restreint à certains types de nœuds."""
    keep = [n for n, d in graph.nodes(data=True) if d["kind"] in kinds]
    return graph.subgraph(keep).copy()


def write_graphml(graph: nx.MultiDiGraph, path: str | Path) -> None:
    """Export GraphML (lisible par Gephi, yEd, networkx…)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, path)

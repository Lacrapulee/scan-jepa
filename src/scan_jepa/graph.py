"""Construction du graphe hétérogène du dépôt (networkx).

Nœuds : Function, File, Asset, Dependency, BuildStep, CIJob (attribut `kind`).
Arêtes : calls, contains, imports, references, executes, reads, writes,
depends_on. C'est un MultiDiGraph dont la
clé d'arête est son type : une même paire de nœuds peut porter plusieurs
relations. Le découpage (type source, relation, type cible) correspondra
directement aux types d'arêtes de `HeteroData` (étape 4).

Tous les langages (Python, Rust, C/C++) alimentent le même graphe : un appel
Rust et un appel Python sont deux arêtes `calls`, l'attribut `language` des
fonctions permet de les distinguer.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import networkx as nx

from .extract_build import extract_build
from .extract_cpp import extract_cpp
from .extract_python import extract_repo
from .extract_rust import extract_rust
from .files import RepoFile, scan_repo
from .model import LangExtraction
from .references import Reference, find_references


def build_graph(files: list[RepoFile], extractions: list[LangExtraction],
                references: list[Reference]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    parse_errors: dict[str, bool] = {}
    unresolved: dict[str, int] = {}
    for ext in extractions:
        parse_errors.update(ext.parse_errors)
        unresolved.update(ext.unresolved)

    # --- Fichiers (File / Asset) -------------------------------------------
    for f in files:
        attrs = dict(kind=f.kind, path=f.path, size=f.size, entropy=f.entropy,
                     language=f.language, magic=f.magic, is_test=f.is_test)
        if not f.is_binary:
            attrs["n_lines"] = f.n_lines
        if f.path in parse_errors:
            attrs["parse_error"] = parse_errors[f.path]
            attrs["unresolved_calls"] = unresolved.get(f.path, 0)
        graph.add_node(f.path, **attrs)

    for ext in extractions:
        # --- Fonctions + contains ------------------------------------------
        for func in ext.functions:
            graph.add_node(
                func.id,
                kind="Function",
                file=func.file,
                qualname=func.qualname,
                language=func.language,
                lineno=func.lineno,
                end_lineno=func.end_lineno,
                n_lines=func.end_lineno - func.lineno + 1,
                is_async=func.is_async,
                is_method=func.is_method,
                is_local=func.is_local,
                n_overloads=func.n_overloads,
                n_calls=func.n_calls,
                unresolved_calls=ext.unresolved.get(func.id, 0),
            )
            if func.file in graph:
                graph.add_edge(func.file, func.id, key="contains", kind="contains")

        # --- Dépendances externes ------------------------------------------
        for dep_id, attrs in sorted(ext.dependencies.items()):
            graph.add_node(dep_id, kind="Dependency", **attrs)

        # --- Autres nœuds (BuildStep, CIJob) -------------------------------
        for node_id, attrs in sorted(ext.extra_nodes.items()):
            graph.add_node(node_id, **attrs)

    # Attributs ajoutés à des nœuds existants (compteurs de risque du shell…)
    for ext in extractions:
        for node_id, attrs in ext.node_attrs.items():
            if node_id in graph:
                graph.nodes[node_id].update(attrs)

    for ext in extractions:
        # --- calls (fonction ou fichier → fonction) --------------------------
        for (caller, callee), edge in sorted(ext.calls.items()):
            graph.add_edge(caller, callee, key="calls", kind="calls",
                           weight=edge.weight, resolution=edge.resolution)
        # --- imports (fichier → fichier ou dépendance) -----------------------
        for (src, dst), (count, lineno) in sorted(ext.imports.items()):
            if graph.has_edge(src, dst, "imports"):
                graph.edges[src, dst, "imports"]["weight"] += count
            else:
                graph.add_edge(src, dst, key="imports", kind="imports",
                               weight=count, lineno=lineno)

    # --- Arêtes génériques (executes, reads, writes, depends_on, contains…) -----
    # On n'invente jamais de nœud : une arête vers une cible inconnue (job absent,
    # fonction main manquante…) est écartée et comptée.
    dropped = 0
    for ext in extractions:
        for (src, dst, kind), attrs in sorted(ext.extra_edges.items()):
            if src not in graph or dst not in graph:
                dropped += 1
            elif graph.has_edge(src, dst, kind):
                graph.edges[src, dst, kind]["weight"] += attrs.get("weight", 1)
            else:
                graph.add_edge(src, dst, key=kind, kind=kind, **attrs)
    graph.graph["n_dropped_edges"] = dropped

    # --- references (fonction ou fichier → fichier ou asset) -----------------
    for ref in references:
        if graph.has_edge(ref.source, ref.target, "references"):
            data = graph.edges[ref.source, ref.target, "references"]
            data["weight"] += 1
            data["embeds"] = data["embeds"] or ref.embeds
        else:
            graph.add_edge(ref.source, ref.target, key="references", kind="references",
                           weight=1, match=ref.match, lineno=ref.lineno,
                           embeds=ref.embeds)

    # Statistiques (scalaires uniquement : GraphML n'accepte pas les dict)
    graph.graph["n_unresolved_imports"] = sum(e.unresolved_imports for e in extractions)
    graph.graph["n_call_sites"] = sum(e.n_call_sites for e in extractions)
    graph.graph["n_unresolved_call_sites"] = sum(sum(e.unresolved.values())
                                                 for e in extractions)
    for ext in extractions:
        key = ext.language.replace("/", "_")
        graph.graph[f"{key}_files"] = len(ext.parse_errors)
        graph.graph[f"{key}_parse_errors"] = sum(ext.parse_errors.values())
        graph.graph[f"{key}_call_sites"] = ext.n_call_sites
        graph.graph[f"{key}_unresolved_calls"] = sum(ext.unresolved.values())
        graph.graph[f"{key}_unresolved_imports"] = ext.unresolved_imports
    return graph


def extract_all(repo_root: str | Path, files: list[RepoFile]) -> list[LangExtraction]:
    paths = [f.path for f in files if not f.is_binary]
    return [
        extract_repo(repo_root).to_extraction(),
        extract_rust(repo_root, paths),
        extract_cpp(repo_root, paths),
        extract_build(repo_root, files),
    ]


def graph_from_repo(repo_root: str | Path) -> nx.MultiDiGraph:
    files = scan_repo(repo_root)
    extractions = extract_all(repo_root, files)
    references = find_references(extractions, [f.path for f in files])
    return build_graph(files, extractions, references)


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

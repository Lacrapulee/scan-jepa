"""Rendu PNG du graphe : une forme/couleur par type de nœud, une couleur par type d'arête."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # rendu sans fenêtre (fichier uniquement)
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Au-delà, les étiquettes deviennent illisibles : on ne les dessine plus
MAX_LABELLED_NODES = 150

NODE_STYLE = {  # type → (forme matplotlib, couleur)
    "Function": ("o", "#4C78A8"),
    "File": ("s", "#F58518"),
    "Asset": ("^", "#E45756"),
    "Dependency": ("D", "#9D9D9D"),
    "BuildStep": ("p", "#54A24B"),
    "CIJob": ("h", "#B279A2"),
}
EDGE_COLOR = {
    "calls": "#4C78A8",
    "contains": "#CCCCCC",
    "imports": "#F58518",
    "references": "#E45756",
    "executes": "#54A24B",
    "reads": "#72B7B2",
    "writes": "#FF9DA6",
    "depends_on": "#B279A2",
}


def _label(node: str, data: dict) -> str:
    kind = data["kind"]
    if kind == "Function":
        return data["qualname"]
    if kind == "Dependency":
        return data["name"]
    if kind in ("BuildStep", "CIJob"):
        return node.split("::", 1)[-1]
    return node  # chemin du fichier


def draw_graph(graph: nx.MultiDiGraph, path: str | Path, title: str | None = None) -> None:
    n = graph.number_of_nodes()
    size = min(6 + n ** 0.5 * 1.5, 40)  # taille de figure qui grandit avec le graphe
    fig, ax = plt.subplots(figsize=(size, size * 0.75))

    # Graine fixe : même graphe → même image
    layout_graph = nx.Graph(graph)
    pos = nx.spring_layout(layout_graph, seed=42, k=1.5 / max(n, 1) ** 0.5)

    # Arêtes, type par type (les `contains` en premier, discrètes, en dessous)
    edge_kinds = sorted({k for _, _, k in graph.edges(keys=True)},
                        key=lambda k: (k != "contains", k))
    for kind in edge_kinds:
        simple = nx.DiGraph()
        simple.add_nodes_from(graph)
        simple.add_edges_from((u, v) for u, v, k in graph.edges(keys=True) if k == kind)
        nx.draw_networkx_edges(
            simple, pos, ax=ax, arrows=True, arrowsize=12, node_size=500,
            edge_color=EDGE_COLOR.get(kind, "#888888"),
            style="dotted" if kind == "contains" else "solid",
            width=1.0 if kind == "contains" else 1.4,
            connectionstyle="arc3,rad=0.08")

    # Nœuds, type par type (une forme par type)
    for kind, (shape, color) in NODE_STYLE.items():
        nodes = [v for v, d in graph.nodes(data=True) if d["kind"] == kind]
        if nodes:
            nx.draw_networkx_nodes(graph, pos, nodelist=nodes, ax=ax, node_size=500,
                                   node_shape=shape, node_color=color)
    if n <= MAX_LABELLED_NODES:
        labels = {v: _label(v, d) for v, d in graph.nodes(data=True)}
        nx.draw_networkx_labels(graph, pos, labels=labels, ax=ax, font_size=7)

    # Légende : types de nœuds puis types d'arêtes
    handles = [Line2D([], [], marker=shape, color=color, linestyle="", markersize=9,
                      label=kind)
               for kind, (shape, color) in NODE_STYLE.items()
               if any(d["kind"] == kind for _, d in graph.nodes(data=True))]
    handles += [Line2D([], [], color=EDGE_COLOR.get(k, "#888888"), label=k,
                       linestyle="dotted" if k == "contains" else "solid")
                for k in edge_kinds]
    if handles:
        ax.legend(handles=handles, loc="upper left", fontsize=8)

    kinds = {}
    for _, d in graph.nodes(data=True):
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    subtitle = " · ".join(f"{v} {k}" for k, v in sorted(kinds.items()))
    subtitle += f" · {graph.number_of_edges()} arêtes"
    ax.set_title(f"{title}\n{subtitle}" if title else subtitle)
    ax.axis("off")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)

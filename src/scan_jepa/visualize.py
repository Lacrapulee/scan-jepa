"""Rendu PNG du graphe d'appels : une couleur par fichier."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # rendu sans fenêtre (fichier uniquement)
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402

# Au-delà, les étiquettes deviennent illisibles : on ne les dessine plus
MAX_LABELLED_NODES = 150


def draw_graph(graph: nx.DiGraph, path: str | Path, title: str | None = None) -> None:
    n = graph.number_of_nodes()
    size = min(6 + n ** 0.5 * 1.5, 40)  # taille de figure qui grandit avec le graphe
    fig, ax = plt.subplots(figsize=(size, size * 0.75))

    files = sorted({d["file"] for _, d in graph.nodes(data=True)})
    cmap = plt.get_cmap("tab20" if len(files) > 10 else "tab10")
    color_of = {f: cmap(i % cmap.N) for i, f in enumerate(files)}

    # Graine fixe : même graphe → même image
    pos = nx.spring_layout(graph, seed=42, k=1.5 / max(n, 1) ** 0.5)
    nx.draw_networkx_edges(graph, pos, ax=ax, arrows=True, arrowsize=12,
                           edge_color="#888888", node_size=600,
                           connectionstyle="arc3,rad=0.08")
    nx.draw_networkx_nodes(graph, pos, ax=ax, node_size=600,
                           node_color=[color_of[graph.nodes[v]["file"]] for v in graph])
    if n <= MAX_LABELLED_NODES:
        labels = {v: graph.nodes[v]["qualname"] for v in graph}
        nx.draw_networkx_labels(graph, pos, labels=labels, ax=ax, font_size=8)

    # Légende : couleur → fichier
    for f in files[:20]:
        ax.scatter([], [], color=color_of[f], label=f)
    if files:
        ax.legend(loc="upper left", fontsize=8, frameon=True,
                  title="fichier" if len(files) <= 20 else "fichier (20 premiers)")

    stats = graph.graph
    subtitle = (f"{n} fonctions · {graph.number_of_edges()} arêtes calls · "
                f"{stats.get('n_unresolved_call_sites', 0)}/{stats.get('n_call_sites', 0)}"
                f" appels non résolus")
    ax.set_title(f"{title}\n{subtitle}" if title else subtitle)
    ax.axis("off")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)

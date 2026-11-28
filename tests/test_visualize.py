"""Tests du rendu PNG."""

import networkx as nx

from scan_jepa.visualize import draw_graph


def _fake_graph(n: int) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for i in range(n):
        g.add_node(f"f{i}.py", kind="File")
    for i in range(n - 1):
        g.add_edge(f"f{i}.py", f"f{i + 1}.py", key="imports", kind="imports")
    return g


def test_draw_small_graph(tmp_path):
    out = tmp_path / "small.png"
    draw_graph(_fake_graph(5), out)
    assert out.stat().st_size > 0


def test_draw_large_graph(tmp_path):
    # Au-delà de 500 nœuds, networkx passe par scipy (bug rencontré sur un vrai dépôt)
    out = tmp_path / "large.png"
    draw_graph(_fake_graph(600), out)
    assert out.stat().st_size > 0

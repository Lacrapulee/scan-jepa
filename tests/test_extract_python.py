"""Tests de l'extracteur Python sur un mini-dépôt dont on connaît le graphe attendu."""

from pathlib import Path

import networkx as nx
import pytest

from scan_jepa.extract_python import extract_repo, module_names_for, parse_file
from scan_jepa.graph import build_graph, write_graphml

MINI_REPO = Path(__file__).parent / "fixtures" / "mini_repo"

EXPECTED_NODES = {
    "main.py::main",
    "pkg/core.py::helper",
    "pkg/core.py::_private",
    "pkg/core.py::Engine.__init__",
    "pkg/core.py::Engine.reset",
    "pkg/core.py::Engine.run",
    "pkg/core.py::Engine.run.step",
    "pkg/utils.py::build",
    "pkg/utils.py::use_module",
    "pkg/utils.py::fetch",
}

EXPECTED_EDGES = {
    ("pkg/core.py::helper", "pkg/core.py::_private"),            # même fichier
    ("pkg/core.py::Engine.__init__", "pkg/core.py::Engine.reset"),  # self.m()
    ("pkg/core.py::Engine.reset", "pkg/core.py::helper"),
    ("pkg/core.py::Engine.run", "pkg/core.py::Engine.run.step"),    # fonction imbriquée
    ("pkg/core.py::Engine.run.step", "pkg/core.py::Engine.reset"),  # self par fermeture
    ("pkg/utils.py::build", "pkg/core.py::Engine.__init__"),        # classe importée
    ("pkg/utils.py::build", "pkg/core.py::helper"),                 # alias + ré-export
    ("pkg/utils.py::use_module", "pkg/core.py::helper"),            # import pkg.core
    ("main.py::main", "pkg/utils.py::build"),                       # entre fichiers
}


@pytest.fixture(scope="module")
def graph() -> nx.DiGraph:
    return build_graph(extract_repo(MINI_REPO))


def test_nodes(graph):
    assert set(graph.nodes) == EXPECTED_NODES


def test_edges(graph):
    assert set(graph.edges) == EXPECTED_EDGES
    assert all(d["kind"] == "calls" for _, _, d in graph.edges(data=True))


def test_edge_weight_counts_call_sites(graph):
    # main() appelle build() deux fois
    assert graph.edges["main.py::main", "pkg/utils.py::build"]["weight"] == 2


def test_unresolved_calls(graph):
    assert graph.nodes["pkg/core.py::Engine.run"]["unresolved_calls"] == 1   # print
    assert graph.nodes["pkg/utils.py::build"]["unresolved_calls"] == 1       # e.run
    assert graph.nodes["pkg/utils.py::fetch"]["unresolved_calls"] == 1       # something
    assert graph.nodes["pkg/core.py::helper"]["unresolved_calls"] == 0


def test_node_attributes(graph):
    fetch = graph.nodes["pkg/utils.py::fetch"]
    assert fetch["kind"] == "Function"
    assert fetch["is_async"] is True
    assert fetch["is_method"] is False
    run = graph.nodes["pkg/core.py::Engine.run"]
    assert run["is_method"] is True
    assert run["lineno"] == 16 and run["n_lines"] == run["end_lineno"] - 15
    assert graph.nodes["pkg/core.py::Engine.run.step"]["is_method"] is False


def test_syntax_error_is_skipped():
    result = extract_repo(MINI_REPO)
    assert result.skipped_files == ["broken.py"]
    assert parse_file(MINI_REPO, MINI_REPO / "broken.py") is None


def test_ids_are_stable():
    # Deux extractions successives → exactement le même graphe
    g1 = build_graph(extract_repo(MINI_REPO))
    g2 = build_graph(extract_repo(MINI_REPO))
    assert list(g1.nodes) == list(g2.nodes)
    assert list(g1.edges(data=True)) == list(g2.edges(data=True))


def test_module_names():
    assert module_names_for("pkg/core.py") == (["pkg.core"], False)
    assert module_names_for("pkg/__init__.py") == (["pkg"], True)
    assert module_names_for("src/lib/x.py") == (["src.lib.x", "lib.x"], False)


def test_graphml_roundtrip(graph, tmp_path):
    out = tmp_path / "g.graphml"
    write_graphml(graph, out)
    loaded = nx.read_graphml(out)
    assert set(loaded.nodes) == EXPECTED_NODES
    assert loaded.number_of_edges() == len(EXPECTED_EDGES)


# --- Cas isolés, écrits à la volée dans un dossier temporaire ---------------

def _graph_of(tmp_path: Path, files: dict[str, str]) -> nx.DiGraph:
    for rel, code in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code, encoding="utf-8")
    return build_graph(extract_repo(tmp_path))


def test_class_scope_not_visible_from_method(tmp_path):
    # En Python, une méthode ne voit PAS les noms du corps de sa classe :
    # `m()` dans `g` désigne la fonction module `m`, pas la méthode `A.m`.
    g = _graph_of(tmp_path, {"a.py": (
        "def m():\n    pass\n"
        "class A:\n"
        "    def m(self):\n        pass\n"
        "    def g(self):\n        m()\n"
    )})
    assert set(g.successors("a.py::A.g")) == {"a.py::m"}


def test_staticmethod_has_no_self(tmp_path):
    g = _graph_of(tmp_path, {"a.py": (
        "class A:\n"
        "    def x(self):\n        pass\n"
        "    @staticmethod\n"
        "    def s(self):\n        self.x()\n"   # `self` est ici un argument ordinaire
        "    def y(self):\n        A.x(self)\n"  # appel via le nom de classe
    )})
    assert list(g.successors("a.py::A.s")) == []
    assert set(g.successors("a.py::A.y")) == {"a.py::A.x"}


def test_definitions_inside_if_blocks(tmp_path):
    g = _graph_of(tmp_path, {"a.py": (
        "import sys\n"
        "if sys.platform == 'win32':\n"
        "    def f():\n        g()\n"
        "def g():\n    pass\n"
    )})
    assert ("a.py::f", "a.py::g") in g.edges


def test_skip_dirs(tmp_path):
    g = _graph_of(tmp_path, {
        "a.py": "def f():\n    pass\n",
        ".venv/lib/x.py": "def hidden():\n    pass\n",
        "__pycache__/y.py": "def hidden():\n    pass\n",
    })
    assert set(g.nodes) == {"a.py::f"}

"""Tests de l'extracteur Python (fonctions, appels, imports, chaînes)."""

from pathlib import Path

import networkx as nx
import pytest

from scan_jepa.extract_python import (
    extract_repo, fold_path, module_names_for, parse_file,
)
from scan_jepa.graph import graph_from_repo

MINI_REPO = Path(__file__).parent / "fixtures" / "mini_repo"

EXPECTED_FUNCTIONS = {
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
    "scripts/prepare.py::load_payload",
    "scripts/prepare.py::checksum",
    "scripts/prepare.py::describe",
}

EXPECTED_CALLS = {
    ("pkg/core.py::helper", "pkg/core.py::_private"),            # même fichier
    ("pkg/core.py::Engine.__init__", "pkg/core.py::Engine.reset"),  # self.m()
    ("pkg/core.py::Engine.reset", "pkg/core.py::helper"),
    ("pkg/core.py::Engine.run", "pkg/core.py::Engine.run.step"),    # fonction imbriquée
    ("pkg/core.py::Engine.run.step", "pkg/core.py::Engine.reset"),  # self par fermeture
    ("pkg/utils.py::build", "pkg/core.py::Engine.__init__"),        # classe importée
    ("pkg/utils.py::build", "pkg/core.py::helper"),                 # alias + ré-export
    ("pkg/utils.py::use_module", "pkg/core.py::helper"),            # import pkg.core
    ("main.py::main", "pkg/utils.py::build"),                       # entre fichiers
    ("main.py", "main.py::main"),                                   # niveau module
}


def _edges_of(graph: nx.MultiDiGraph, kind: str) -> set[tuple[str, str]]:
    # Partie Python uniquement : la source est un fichier .py ou une de ses fonctions
    return {(u, v) for u, v, k in graph.edges(keys=True)
            if k == kind and u.split("::")[0].endswith(".py")}


@pytest.fixture(scope="module")
def graph() -> nx.MultiDiGraph:
    return graph_from_repo(MINI_REPO)


def test_function_nodes(graph):
    functions = {n for n, d in graph.nodes(data=True)
                 if d["kind"] == "Function" and d["language"] == "python"}
    assert functions == EXPECTED_FUNCTIONS


def test_call_edges(graph):
    assert _edges_of(graph, "calls") == EXPECTED_CALLS


def test_edge_weight_counts_call_sites(graph):
    # main() appelle build() deux fois
    assert graph.edges["main.py::main", "pkg/utils.py::build", "calls"]["weight"] == 2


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
    g1 = graph_from_repo(MINI_REPO)
    g2 = graph_from_repo(MINI_REPO)
    assert list(g1.nodes(data=True)) == list(g2.nodes(data=True))
    assert list(g1.edges(keys=True, data=True)) == list(g2.edges(keys=True, data=True))


def test_module_names():
    assert module_names_for("pkg/core.py") == (["pkg.core"], False)
    assert module_names_for("pkg/__init__.py") == (["pkg"], True)
    assert module_names_for("src/lib/x.py") == (["src.lib.x", "lib.x"], False)


# --- Imports -----------------------------------------------------------------

def test_import_edges(graph):
    assert _edges_of(graph, "imports") == {
        ("main.py", "pkg/utils.py"),          # from pkg.utils import build
        ("pkg/__init__.py", "pkg/core.py"),   # from .core import helper
        ("pkg/utils.py", "pkg/core.py"),      # import pkg.core + from .core import …
        ("pkg/utils.py", "pkg/__init__.py"),  # from pkg import helper
        ("scripts/prepare.py", "dep::py::os"),    # externe
    }
    assert graph.edges["pkg/utils.py", "pkg/core.py", "imports"]["weight"] == 2


def test_dependency_nodes(graph):
    deps = {n: d for n, d in graph.nodes(data=True)
            if d["kind"] == "Dependency" and d["ecosystem"] == "py"}
    assert set(deps) == {"dep::py::os"}
    assert deps["dep::py::os"]["is_stdlib"] is True


# --- Chemins recollés -----------------------------------------------------

@pytest.mark.parametrize("code, expected", [
    ('"a/b.txt"', "a/b.txt"),
    ('os.path.join("a", "b", "c.xz")', "a/b/c.xz"),
    ('Path("a") / "b.txt"', "a/b.txt"),
    ('"tests/" + "x.bin"', "tests/x.bin"),
    ('os.path.join(base, "x.bin")', None),   # dépend d'une variable
    ('f"{x}/y"', None),
])
def test_fold_path(code, expected):
    import ast
    assert fold_path(ast.parse(code, mode="eval").body) == expected


# --- Cas isolés, écrits à la volée dans un dossier temporaire ---------------

def _graph_of(tmp_path: Path, files: dict[str, str]) -> nx.MultiDiGraph:
    for rel, code in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code, encoding="utf-8")
    return graph_from_repo(tmp_path)


def test_class_scope_not_visible_from_method(tmp_path):
    # En Python, une méthode ne voit PAS les noms du corps de sa classe :
    # `m()` dans `g` désigne la fonction module `m`, pas la méthode `A.m`.
    g = _graph_of(tmp_path, {"a.py": (
        "def m():\n    pass\n"
        "class A:\n"
        "    def m(self):\n        pass\n"
        "    def g(self):\n        m()\n"
    )})
    assert _edges_of(g, "calls") == {("a.py::A.g", "a.py::m")}


def test_staticmethod_has_no_self(tmp_path):
    g = _graph_of(tmp_path, {"a.py": (
        "class A:\n"
        "    def x(self):\n        pass\n"
        "    @staticmethod\n"
        "    def s(self):\n        self.x()\n"   # `self` est ici un argument ordinaire
        "    def y(self):\n        A.x(self)\n"  # appel via le nom de classe
    )})
    assert _edges_of(g, "calls") == {("a.py::A.y", "a.py::A.x")}


def test_definitions_inside_if_blocks(tmp_path):
    g = _graph_of(tmp_path, {"a.py": (
        "import sys\n"
        "if sys.platform == 'win32':\n"
        "    def f():\n        g()\n"
        "def g():\n    pass\n"
    )})
    assert ("a.py::f", "a.py::g") in _edges_of(g, "calls")


def test_skip_dirs(tmp_path):
    g = _graph_of(tmp_path, {
        "a.py": "def f():\n    pass\n",
        ".venv/lib/x.py": "def hidden():\n    pass\n",
        "__pycache__/y.py": "def hidden():\n    pass\n",
        ".github/workflows/ci.yml": "on: push\n",   # dossier caché, mais PAS ignoré
    })
    assert set(g.nodes) == {"a.py", "a.py::f", ".github/workflows/ci.yml"}
    assert g.nodes[".github/workflows/ci.yml"]["language"] == "github-actions"


def test_relative_import_outside_repo_is_unresolved(tmp_path):
    g = _graph_of(tmp_path, {"a.py": "from .. import x\nfrom .missing import y\n"})
    assert _edges_of(g, "imports") == set()
    assert g.graph["python_unresolved_imports"] == 1   # `from ..` est ignoré d'office

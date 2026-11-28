"""Tests des arêtes `references` (chaîne littérale → fichier du dépôt)."""

from pathlib import Path

import networkx as nx
import pytest

from scan_jepa.graph import graph_from_repo, write_graphml
from scan_jepa.references import PathIndex

MINI_REPO = Path(__file__).parent / "fixtures" / "mini_repo"

REPO_PATHS = [
    "README.md", "setup.py",
    "pkg/core.py", "pkg/settings.toml",
    "tests/files/bad.xz",
    "a/config.json", "b/config.json",  # même nom dans deux dossiers → ambigu
]


@pytest.mark.parametrize("literal, from_file, expected", [
    ("tests/files/bad.xz", "setup.py", ("tests/files/bad.xz", "exact")),
    ("./tests/files/bad.xz", "setup.py", ("tests/files/bad.xz", "exact")),
    ("tests\\files\\bad.xz", "setup.py", ("tests/files/bad.xz", "exact")),  # Windows
    ("settings.toml", "pkg/core.py", ("pkg/settings.toml", "relative")),
    ("../README.md", "pkg/core.py", ("README.md", "relative")),
    ("files/bad.xz", "setup.py", ("tests/files/bad.xz", "suffix")),
    ("bad.xz", "setup.py", ("tests/files/bad.xz", "suffix")),
    ("config.json", "setup.py", None),          # ambigu → pas d'arête
    ("tests/files", "setup.py", None),          # un dossier, pas un fichier
    ("/etc/passwd", "setup.py", None),          # absolu
    ("https://x.org/README.md", "setup.py", None),
    ("hello world", "setup.py", None),
    ("setup.py", "setup.py", None),             # un fichier qui se cite lui-même
])
def test_path_index(literal, from_file, expected):
    assert PathIndex(REPO_PATHS).resolve(literal, from_file) == expected


@pytest.fixture(scope="module")
def graph() -> nx.MultiDiGraph:
    return graph_from_repo(MINI_REPO)


def test_reference_edges(graph):
    refs = {(u, v, d["match"]) for u, v, k, d in graph.edges(keys=True, data=True)
            if k == "references"}
    assert refs == {
        ("scripts/prepare.py::load_payload", "tests/files/bad.xz", "exact"),
        ("scripts/prepare.py::checksum", "tests/files/bad.xz", "suffix"),
        ("scripts/prepare.py::describe", "README.md", "exact"),
        ("pkg/core.py", "pkg/settings.toml", "relative"),   # niveau module
        ("native/rust/src/lib.rs", "tests/files/bad.xz", "relative"),  # include_bytes!
        ("native/cpp/main.cpp::app.Loader.parse", "tests/files/bad.xz", "relative"),
        ("native/rust/build.rs::main", "tests/files/bad.xz", "relative"),
        ("Makefile::check", "tests/files/bad.xz", "exact"),     # via $(PAYLOAD)
        ("Makefile::prepare", "README.md", "exact"),
        ("build.sh::unpack", "tests/files/bad.xz", "exact"),    # via "$PAYLOAD"
    }


def test_file_and_asset_nodes(graph):
    kinds = {n: d["kind"] for n, d in graph.nodes(data=True)}
    assert kinds["tests/files/bad.xz"] == "Asset"
    assert kinds["pkg/settings.toml"] == "File"
    assert graph.nodes["broken.py"]["parse_error"] is True
    assert graph.nodes["main.py"]["parse_error"] is False


def test_contains_edges(graph):
    contains = {(u, v) for u, v, k in graph.edges(keys=True) if k == "contains"}
    functions = {n for n, d in graph.nodes(data=True) if d["kind"] == "Function"}
    # Chaque fonction est contenue par exactement un fichier : le sien
    to_functions = {(u, v) for u, v in contains if v in functions}
    assert {v for _, v in to_functions} == functions
    assert all(v.split("::")[0] == u for u, v in to_functions)


def test_xz_like_chain(graph):
    """Le scénario visé : on doit pouvoir remonter de l'asset binaire à tous
    les codes qui le lisent ou l'intègrent, et à leurs fichiers."""
    readers = {u for u, _, k in graph.in_edges("tests/files/bad.xz", keys=True)
               if k == "references"}
    files = {graph.nodes[r].get("file", r) for r in readers}
    assert files == {"scripts/prepare.py", "native/rust/src/lib.rs", "native/cpp/main.cpp",
                     "native/rust/build.rs", "Makefile", "build.sh"}


def test_graphml_roundtrip(graph, tmp_path):
    out = tmp_path / "g.graphml"
    write_graphml(graph, out)
    loaded = nx.read_graphml(out)
    assert set(loaded.nodes) == set(graph.nodes)
    assert loaded.number_of_edges() == graph.number_of_edges()

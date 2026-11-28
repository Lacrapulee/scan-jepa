"""Tests de l'extracteur Rust (tree-sitter)."""

from pathlib import Path

import networkx as nx
import pytest

from scan_jepa.extract_rust import _module_path
from scan_jepa.graph import graph_from_repo

MINI_REPO = Path(__file__).parent / "fixtures" / "mini_repo"
R = "native/rust/src/"


def _edges(graph, kind, prefix=R):
    return {(u, v, d.get("resolution")) for u, v, k, d in graph.edges(keys=True, data=True)
            if k == kind and u.startswith(prefix)}


@pytest.fixture(scope="module")
def graph() -> nx.MultiDiGraph:
    return graph_from_repo(MINI_REPO)


def test_rust_functions(graph):
    funcs = {n for n, d in graph.nodes(data=True)
             if d["kind"] == "Function" and d["language"] == "rust"}
    assert funcs == {
        R + "lib.rs::start",
        R + "engine.rs::Engine.new",
        R + "engine.rs::Engine.run",
        R + "engine.rs::Engine.reset",
        R + "engine.rs::Engine.fmt",
        R + "engine.rs::helper",
        R + "util.rs::log",
        R + "util.rs::checksum",
        R + "util.rs::shadow",
        "native/rust/build.rs::main",          # script de build Cargo
    }


def test_trait_impls_are_merged(graph):
    # `fmt` de Display et de Debug : même qualname → un seul nœud
    assert graph.nodes[R + "engine.rs::Engine.fmt"]["n_overloads"] == 2
    assert graph.nodes[R + "engine.rs::Engine.new"]["is_method"] is True
    assert graph.nodes[R + "engine.rs::helper"]["is_method"] is False


def test_rust_calls(graph):
    assert _edges(graph, "calls") == {
        (R + "lib.rs::start", R + "engine.rs::Engine.new", "scope"),     # use + Type::f
        (R + "lib.rs::start", R + "util.rs::checksum", "scope"),         # util::f
        (R + "engine.rs::Engine.new", R + "util.rs::log", "scope"),      # use crate::…
        (R + "engine.rs::Engine.run", R + "engine.rs::Engine.reset", "scope"),  # self
        (R + "engine.rs::Engine.run", R + "engine.rs::helper", "scope"),  # dans assert_eq!
    }


def test_rust_unresolved(graph):
    assert graph.nodes[R + "lib.rs::start"]["unresolved_calls"] == 1     # e.run()
    assert graph.nodes[R + "util.rs::checksum"]["unresolved_calls"] == 3  # iter/map/sum
    assert graph.nodes[R + "util.rs::shadow"]["unresolved_calls"] == 1   # unknown_fn


def test_rust_imports(graph):
    imports = {(u, v) for u, v, k in graph.edges(keys=True) if k == "imports"
               and u.startswith("native/rust/")}
    assert imports == {
        (R + "lib.rs", R + "engine.rs"),        # mod engine; + use engine::Engine
        (R + "lib.rs", R + "util.rs"),          # mod util;
        (R + "engine.rs", R + "util.rs"),       # use crate::util::log
        ("native/rust/Cargo.toml", "dep::rs::serde"),
    }
    assert graph.edges[R + "lib.rs", R + "engine.rs", "imports"]["weight"] == 2
    assert graph.nodes["dep::rs::serde"]["is_stdlib"] is False


def test_include_bytes_embeds(graph):
    edge = graph.edges[R + "lib.rs", "tests/files/bad.xz", "references"]
    assert edge["embeds"] is True and edge["match"] == "relative"


@pytest.mark.parametrize("rel, crate_dir, expected", [
    ("c/src/lib.rs", "c", ()),
    ("c/src/main.rs", "c", ()),
    ("c/src/engine.rs", "c", ("engine",)),
    ("c/src/a/mod.rs", "c", ("a",)),
    ("c/src/a/b.rs", "c", ("a", "b")),
    ("c/src/bin/tool.rs", "c", ()),
    ("c/tests/it.rs", "c", ()),
    ("c/tests/common/mod.rs", "c", ("common",)),
    ("c/build.rs", "c", ()),
    ("src/lib.rs", "", ()),
])
def test_module_path(rel, crate_dir, expected):
    assert _module_path(rel, crate_dir) == expected


def _graph_of(tmp_path: Path, files: dict[str, str]) -> nx.MultiDiGraph:
    for rel, code in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code, encoding="utf-8")
    return graph_from_repo(tmp_path)


def test_workspace_cross_crate_call(tmp_path):
    g = _graph_of(tmp_path, {
        "core/Cargo.toml": '[package]\nname = "my-core"\n',
        "core/src/lib.rs": "pub fn shared() {}\n",
        "app/Cargo.toml": ('[package]\nname = "app"\n[dependencies]\n'
                           'my-core = { path = "../core" }\nrand = "0.8"\n'),
        "app/src/main.rs": "use my_core::shared;\nfn main() { shared(); my_core::shared(); }\n",
    })
    calls = {(u, v) for u, v, k in g.edges(keys=True) if k == "calls"}
    assert calls == {("app/src/main.rs::main", "core/src/lib.rs::shared")}
    assert g.edges["app/src/main.rs::main", "core/src/lib.rs::shared", "calls"]["weight"] == 2
    # Dépendance `path` interne au dépôt → pas de nœud Dependency ; `rand` → oui
    deps = {n for n, d in g.nodes(data=True) if d["kind"] == "Dependency"}
    assert deps == {"dep::rs::rand"}
    assert ("app/src/main.rs", "core/src/lib.rs") in {
        (u, v) for u, v, k in g.edges(keys=True) if k == "imports"}


def test_nested_fn_and_inline_mod(tmp_path):
    g = _graph_of(tmp_path, {
        "Cargo.toml": '[package]\nname = "x"\n',
        "src/lib.rs": (
            "mod inner {\n    pub fn deep() {}\n}\n"
            "fn outer() {\n    fn local() {}\n    local();\n    inner::deep();\n"
            "    std::fs::read(\"x\");\n}\n"),
    })
    calls = {(u, v) for u, v, k in g.edges(keys=True) if k == "calls"}
    assert calls == {("src/lib.rs::outer", "src/lib.rs::outer.local"),
                     ("src/lib.rs::outer", "src/lib.rs::inner.deep")}
    assert g.nodes["src/lib.rs::outer"]["unresolved_calls"] == 1   # std::fs::read


def test_syntax_error_still_extracts(tmp_path):
    # tree-sitter est tolérant : un fichier cassé donne quand même des nœuds
    g = _graph_of(tmp_path, {
        "Cargo.toml": '[package]\nname = "x"\n',
        "src/lib.rs": "fn ok() {}\nfn broken( {\n",
    })
    assert "src/lib.rs::ok" in g
    assert g.nodes["src/lib.rs"]["parse_error"] is True


def test_crate_used_by_its_own_tests(tmp_path):
    # Un test d'intégration désigne sa propre bibliothèque par le nom du crate
    g = _graph_of(tmp_path, {
        "Cargo.toml": '[package]\nname = "my-lib"\n',
        "src/lib.rs": "pub fn f() {}\n",
        "src/main.rs": "fn main() { my_lib::f(); }\n",
        "tests/it.rs": "use my_lib::f;\nfn check() { f(); }\n",
    })
    calls = {(u, v) for u, v, k in g.edges(keys=True) if k == "calls"}
    assert calls == {("src/main.rs::main", "src/lib.rs::f"),
                     ("tests/it.rs::check", "src/lib.rs::f")}
    imports = {(u, v) for u, v, k in g.edges(keys=True) if k == "imports"}
    assert ("tests/it.rs", "src/lib.rs") in imports      # lib.rs, pas main.rs

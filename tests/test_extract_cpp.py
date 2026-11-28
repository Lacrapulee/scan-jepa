"""Tests de l'extracteur C / C++ (tree-sitter)."""

from pathlib import Path

import networkx as nx
import pytest

from scan_jepa.graph import graph_from_repo

MINI_REPO = Path(__file__).parent / "fixtures" / "mini_repo"
C = "native/cpp/"


@pytest.fixture(scope="module")
def graph() -> nx.MultiDiGraph:
    return graph_from_repo(MINI_REPO)


def test_cpp_functions(graph):
    funcs = {n: d for n, d in graph.nodes(data=True)
             if d["kind"] == "Function" and d["language"] in ("c", "cpp")}
    assert set(funcs) == {
        C + "util.c::helper",
        C + "util.c::compute",
        C + "main.cpp::helper",
        C + "main.cpp::app.Loader.load",     # méthode définie dans la classe
        C + "main.cpp::app.Loader.parse",    # méthode définie hors de la classe
        C + "main.cpp::app.run",
        C + "main.cpp::main",
    }
    assert funcs[C + "util.c::helper"]["is_local"] is True        # static
    assert funcs[C + "util.c::compute"]["is_local"] is False
    assert funcs[C + "util.c::compute"]["language"] == "c"
    assert funcs[C + "main.cpp::app.Loader.parse"]["is_method"] is True
    assert funcs[C + "main.cpp::app.run"]["is_method"] is False


def test_cpp_calls(graph):
    calls = {(u, v, d["resolution"]) for u, v, k, d in graph.edges(keys=True, data=True)
             if k == "calls" and u.startswith(C)}
    assert calls == {
        (C + "main.cpp::app.Loader.load", C + "main.cpp::app.Loader.parse", "scope"),  # this->
        # Le helper static de util.c est invisible depuis main.cpp
        (C + "main.cpp::app.Loader.parse", C + "main.cpp::helper", "scope"),
        # Nom global défini dans un autre fichier, de façon unique
        (C + "main.cpp::app.Loader.parse", C + "util.c::compute", "unique_name"),
        (C + "main.cpp::main", C + "main.cpp::app.run", "scope"),                   # app::run
        (C + "util.c::compute", C + "util.c::helper", "scope"),
    }
    assert graph.nodes[C + "main.cpp::app.run"]["unresolved_calls"] == 1   # l.load()


def test_includes(graph):
    imports = {(u, v) for u, v, k in graph.edges(keys=True)
               if k == "imports" and u.startswith(C)}
    assert imports == {
        (C + "util.c", C + "util.h"),
        (C + "util.c", "dep::c::stdio.h"),
        (C + "main.cpp", C + "util.h"),
        (C + "main.cpp", "dep::c::vector"),
        # "missing_config.h" (en-tête généré, absent) : non résolu, pas d'arête
    }
    assert graph.graph["c_cpp_unresolved_imports"] == 1
    assert graph.nodes["dep::c::stdio.h"]["is_stdlib"] is True


def test_cpp_string_reference(graph):
    edge = graph.edges[C + "main.cpp::app.Loader.parse", "tests/files/bad.xz", "references"]
    assert edge["match"] == "relative" and edge["embeds"] is False


def _graph_of(tmp_path: Path, files: dict[str, str]) -> nx.MultiDiGraph:
    for rel, code in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code, encoding="utf-8")
    return graph_from_repo(tmp_path)


def test_overloads_are_merged(tmp_path):
    g = _graph_of(tmp_path, {"a.cpp": (
        "int f(int x) { return x; }\n"
        "double f(double x) { return x; }\n"
        "int g() { return f(1); }\n")})
    assert g.nodes["a.cpp::f"]["n_overloads"] == 2
    assert ("a.cpp::g", "a.cpp::f") in {(u, v) for u, v, k in g.edges(keys=True)
                                        if k == "calls"}


def test_ambiguous_global_name_is_unresolved(tmp_path):
    # Deux `main` dans deux programmes différents : un appel ne peut pas choisir
    g = _graph_of(tmp_path, {
        "a.c": "int tool(void) { return 0; }\nint main(void) { return 0; }\n",
        "b.c": "int tool(void) { return 1; }\nint other(void) { return tool(); }\n",
        "c.c": "int caller(void) { return tool(); }\n",
    })
    calls = {(u, v) for u, v, k in g.edges(keys=True) if k == "calls"}
    assert ("b.c::other", "b.c::tool") in calls        # même fichier : priorité
    assert not any(u == "c.c::caller" for u, _ in calls)
    assert g.nodes["c.c::caller"]["unresolved_calls"] == 1


def test_function_pointer_is_dynamic(tmp_path):
    g = _graph_of(tmp_path, {"a.c": (
        "static int impl(void) { return 0; }\n"
        "int (*resolver(void))(void) { return impl; }\n"   # façon IFUNC
        "int use(int (*fp)(void)) { return (*fp)(); }\n")})
    assert g.nodes["a.c::use"]["unresolved_calls"] == 1
    assert "a.c::resolver" in g


# --- Macros et fins de ligne (défauts trouvés sur zlib) -----------------------

def test_keyword_and_annotation_macros(tmp_path):
    g = _graph_of(tmp_path, {
        "zconf.h": "#ifndef ZCONF_H\n#define ZCONF_H\n#define local static\n"
                   "#ifdef _WIN32\n#  define ZEXPORT WINAPI\n#else\n#  define ZEXPORT\n#endif\n"
                   "#endif\n",
        "a.c": ('#include "zconf.h"\n'
                "local int helper(int x) { return x; }\n"
                "int ZEXPORT api(int x) { return helper(x); }\n"
                "int WINAPI entry(void) { return api(1); }\n"),   # WINAPI : défini hors dépôt
    })
    assert g.nodes["a.c"]["parse_error"] is False
    assert g.nodes["a.c::helper"]["is_local"] is True    # `local` = static
    calls = {(u, v) for u, v, k in g.edges(keys=True) if k == "calls"}
    assert calls == {("a.c::api", "a.c::helper"), ("a.c::entry", "a.c::api")}
    # Les lignes de préprocesseur ne sont jamais réécrites : la garde reste intacte
    assert g.nodes["zconf.h"]["parse_error"] is False


def test_value_macros_are_not_erased(tmp_path):
    # MAXLEN est une constante, pas une annotation : l'effacer casserait le code
    g = _graph_of(tmp_path, {"a.c": (
        "#define MAXLEN 16\n"
        "int f(void) { int a[MAXLEN]; return MAXLEN; }\n")})
    assert g.nodes["a.c"]["parse_error"] is False and "a.c::f" in g


def test_crlf_line_continuation(tmp_path):
    p = tmp_path / "a.c"
    # Fichier aux fins de ligne Windows (CRLF), avec une continuation de macro :
    # l'analyse doit réussir et les numéros de ligne rester ceux du fichier
    p.write_bytes(b"#define TWICE(a) \\\r\n    ((a) * 2)\r\nint f(int x) {\r\n"
                  b"    return TWICE(x);\r\n}\r\n")
    g = graph_from_repo(tmp_path)
    assert g.nodes["a.c"]["parse_error"] is False
    assert g.nodes["a.c::f"]["lineno"] == 3     # numéros de ligne inchangés


def test_type_macro_is_never_erased(tmp_path):
    # Cas réel de zlib : `uLong` est une macro, mais vers un TYPE (z_uLong).
    # L'effacer casserait la signature : elle ne doit pas être prise pour une
    # annotation, contrairement à ZEXPORT ; `local` vaut static ou rien.
    g = _graph_of(tmp_path, {
        "zconf.h": ("typedef unsigned long z_uLong;\n"
                    "#define uLong z_uLong\n"
                    "#ifdef OLD\n#  define local\n#else\n#  define local static\n#endif\n"
                    "#ifdef _WIN32\n#  define ZEXPORT __declspec(dllexport)\n"
                    "#else\n#  define ZEXPORT\n#endif\n"),
        "a.c": ('#include "zconf.h"\n'
                "local uLong mix(uLong a) { return a; }\n"
                "uLong ZEXPORT adler(uLong a) { return mix(a); }\n"),
    })
    assert g.nodes["a.c"]["parse_error"] is False
    assert g.nodes["a.c::mix"]["is_local"] is True
    assert ("a.c::adler", "a.c::mix") in {(u, v) for u, v, k in g.edges(keys=True)
                                          if k == "calls"}

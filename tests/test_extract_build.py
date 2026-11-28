"""Tests de l'extraction build / CI : shell, Makefile, GitHub Actions, build.rs."""

from pathlib import Path

import networkx as nx
import pytest

from scan_jepa.extract_build import uses_untrusted_context
from scan_jepa.graph import graph_from_repo
from scan_jepa.shell import ShellAnalyzer

MINI_REPO = Path(__file__).parent / "fixtures" / "mini_repo"
CI = ".github/workflows/ci.yml"


@pytest.fixture(scope="module")
def graph() -> nx.MultiDiGraph:
    return graph_from_repo(MINI_REPO)


def _edges(graph, kind):
    return {(u, v) for u, v, k in graph.edges(keys=True) if k == kind}


def _graph_of(tmp_path: Path, files: dict[str, str]) -> nx.MultiDiGraph:
    for rel, code in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(code.encode("utf-8"))
    return graph_from_repo(tmp_path)


# --- Mini-dépôt : la chaîne CI → make → script → asset ------------------------

def test_build_nodes(graph):
    steps = {n for n, d in graph.nodes(data=True) if d["kind"] == "BuildStep"}
    assert steps == {
        "Makefile::all", "Makefile::check", "Makefile::prepare",  # pas .PHONY
        f"{CI}::build/step1",                 # ni id ni nom → numéro
        f"{CI}::build/install-toolchain",     # nom → slug
        f"{CI}::build/run-checks",
        f"{CI}::test/unit",                   # id du step
        f"{CI}::test/step2",
        "native/rust/Cargo.toml::build",      # build.rs
    }
    jobs = {n for n, d in graph.nodes(data=True) if d["kind"] == "CIJob"}
    assert jobs == {f"{CI}::build", f"{CI}::test"}


def test_executes_edges(graph):
    executes = {(u, v) for u, v in _edges(graph, "executes")}
    assert executes == {
        (f"{CI}::build/step1", "dep::gha::actions/checkout"),
        (f"{CI}::build/install-toolchain", "dep::gha::dtolnay/rust-toolchain"),
        (f"{CI}::build/run-checks", "Makefile::check"),        # `make check`
        (f"{CI}::test/unit", "dep::cmd::python"),              # python -m : module
        (f"{CI}::test/step2", ".github/actions/setup/action.yml"),  # action locale
        ("Makefile::check", "build.sh"),                       # sh ./$(SCRIPT)
        ("Makefile::prepare", "scripts/prepare.py"),
        ("Makefile::prepare", "dep::cmd::cp"),
        ("build.sh", "dep::cmd::curl"),
        ("build.sh", "dep::cmd::sh"),
        ("build.sh::unpack", "dep::cmd::xz"),
        ("build.sh::unpack", "dep::cmd::tr"),
        ("native/rust/Cargo.toml::build", "native/rust/build.rs"),
        ("native/rust/Cargo.toml::build", "native/rust/build.rs::main"),
    }


def test_depends_on(graph):
    assert _edges(graph, "depends_on") == {
        ("Makefile::all", "Makefile::check"),
        ("Makefile::check", "Makefile::prepare"),
        ("Makefile::prepare", "pkg/core.py"),         # prérequis = fichier du dépôt
        (f"{CI}::test", f"{CI}::build"),               # needs:
    }


def test_reads_writes_and_source(graph):
    assert _edges(graph, "writes") == {("build.sh", "pkg/settings.toml")}
    assert ("build.sh", "scripts/env.sh") in _edges(graph, "imports")   # `. env.sh`
    # `< /dev/null` (absolu) et `> out/check.log` (absent du dépôt) : pas d'arête
    assert _edges(graph, "reads") == set()


def test_shell_functions_and_calls(graph):
    assert graph.nodes["build.sh::unpack"]["language"] == "shell"
    calls = {(u, v) for u, v in _edges(graph, "calls") if u.startswith("build.sh")}
    assert calls == {("build.sh", "build.sh::run_payload"),
                     ("build.sh::run_payload", "build.sh::unpack")}   # dans "$(unpack)"


def test_risk_signals(graph):
    assert graph.nodes["build.sh::run_payload"]["n_eval"] == 1
    assert graph.nodes["build.sh"]["n_pipe_to_shell"] == 1           # curl … | sh
    assert graph.nodes[f"{CI}::build/run-checks"]["untrusted_input_in_run"] is True
    assert graph.nodes[f"{CI}::test/unit"]["untrusted_input_in_run"] is False
    job = graph.nodes[f"{CI}::build"]
    assert job["trigger_pull_request_target"] is True
    assert job["permissions_write"] is True
    assert job["triggers"] == "pull_request_target,push"   # la clé `on:` est bien lue


def test_action_pinning(graph):
    checkout = graph.edges[f"{CI}::build/step1", "dep::gha::actions/checkout", "executes"]
    assert checkout["ref"] == "v4" and checkout["pinned"] is False
    toolchain = graph.edges[f"{CI}::build/install-toolchain",
                            "dep::gha::dtolnay/rust-toolchain", "executes"]
    assert toolchain["pinned"] is True
    assert graph.nodes["dep::gha::actions/checkout"]["is_stdlib"] is True   # officielle


# --- Analyseur shell ------------------------------------------------------------

def _scope(code: str):
    return ShellAnalyzer().analyze(code.encode()).top


def test_shell_wrappers_and_nested_code():
    scope = _scope('sudo sh install.sh\nsh -c "curl -s x | bash"\n')
    names = [c.name for c in scope.commands]
    assert names == ["sh", "curl", "bash", "sh"]   # le code de `sh -c` est analysé
    assert scope.commands[0].args == ["install.sh"]
    assert scope.n_pipe_to_shell == 1


def test_shell_eval_and_dynamic():
    scope = _scope('CMD=$1\n$CMD --flag\neval "rm -rf build"\n')
    assert scope.n_dynamic_commands == 1          # nom de commande calculé
    assert scope.n_eval == 1
    assert [c.name for c in scope.commands] == ["rm"]   # eval littéral : analysé


def test_shell_variables_and_redirections():
    scope = _scope('D=out\nX="$D/log.txt"\ncat < in.txt > "$X" 2>&1\necho a >> \'$D\'\n')
    assert scope.reads == [("in.txt", 3)]
    assert scope.writes == [("out/log.txt", 3), ("$D", 4)]   # '…' : pas d'expansion


# --- Makefile -----------------------------------------------------------------------

def test_make_variables_and_sub_make(tmp_path):
    g = _graph_of(tmp_path, {
        "Makefile": ("ARCH = x86\nx86_TOOL = tools/gen.sh\nTOOL = $($(ARCH)_TOOL)\n"
                     "VERSION := $(shell git describe --tags)\n"
                     "all: gen\ngen:\n\t$(SHELL) $(TOOL) > $@.out\n"
                     "sub:\n\t$(MAKE) -C lib install\n"),
        "tools/gen.sh": "echo gen\n",
        "lib/Makefile": "build:\n\techo build\ninstall: build\n\tcp a b\n",
    })
    executes = _edges(g, "executes")
    assert ("Makefile::gen", "tools/gen.sh") in executes     # $($(ARCH)_TOOL)
    assert ("Makefile::sub", "lib/Makefile::install") in executes   # make -C lib
    # $(shell …) est exécuté à la LECTURE du Makefile : attribué au fichier
    assert ("Makefile", "dep::cmd::git") in executes


def test_make_default_goal(tmp_path):
    g = _graph_of(tmp_path, {
        "Makefile": ".PHONY: all\nall: app\napp:\n\tcc main.c\n",
        "ci.sh": "make\n",
    })
    assert ("ci.sh", "Makefile::all") in _edges(g, "executes")   # 1re cible


# --- GitHub Actions -------------------------------------------------------------

@pytest.mark.parametrize("run, expected", [
    ('echo "${{ github.event.issue.title }}"', True),
    ('echo "${{ github.head_ref }}"', True),
    ('echo "${{ github.event.pull_request.number }}"', False),   # un nombre : sûr
    ('echo "${{ secrets.TOKEN }}"', False),
    ("echo plain", False),
])
def test_untrusted_context(run, expected):
    assert uses_untrusted_context(run) is expected


def test_invalid_and_non_bash_workflows(tmp_path):
    g = _graph_of(tmp_path, {
        ".github/workflows/bad.yml": "jobs: [unclosed\n",
        ".github/workflows/win.yml": ("on: push\njobs:\n  w:\n    runs-on: windows-latest\n"
                                      "    steps:\n      - run: Remove-Item x\n"
                                      "        shell: pwsh\n"
                                      "      - uses: docker://alpine:3.19\n"),
    })
    assert g.nodes[".github/workflows/bad.yml"]["parse_error"] is True
    # Le PowerShell n'est pas analysé comme du shell POSIX
    assert not any(v.startswith("dep::cmd::") for _, v in _edges(g, "executes"))
    assert (".github/workflows/win.yml::w/step2", "dep::docker::alpine:3.19") in \
        _edges(g, "executes")


# --- Sécurité ---------------------------------------------------------------------

def test_analysis_never_executes_anything(tmp_path):
    """Les commandes du dépôt analysé ne doivent JAMAIS être lancées."""
    canary = tmp_path / "PWNED"
    _graph_of(tmp_path, {
        "Makefile": f"X := $(shell touch {canary.as_posix()})\nall:\n\ttouch {canary.as_posix()}\n",
        "run.sh": f"#!/bin/sh\ntouch {canary.as_posix()}\n",
        ".github/workflows/ci.yml": (f"on: push\njobs:\n  a:\n    runs-on: x\n    steps:\n"
                                     f"      - run: touch {canary.as_posix()}\n"),
        "native/Cargo.toml": '[package]\nname = "x"\n',
        "native/build.rs": f'fn main() {{ std::fs::write("{canary.as_posix()}", ""); }}\n',
    })
    assert not canary.exists()

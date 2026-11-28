"""Build et CI : scripts shell, Makefiles, workflows GitHub Actions, build.rs.

Analogie vision : le code de l'application est le sujet de la photo ; le build et
la CI sont le pipeline de traitement de la photo. Ce pipeline tourne avec beaucoup
de droits et peu de relecture : c'est là qu'a frappé xz-utils (un script de build
lisait un fichier de test et l'injectait dans la compilation).

Nouveaux nœuds :
  - BuildStep : cible de Makefile (`Makefile::check`), step de CI
                (`ci.yml::build/run-tests`), script de build Cargo (`Cargo.toml::build`)
  - CIJob     : job de workflow (`ci.yml::build`)
  - Dependency `dep::cmd::curl` (commande externe), `dep::gha::actions/checkout`
    (action GitHub), `dep::docker::image`
Nouvelles arêtes :
  - executes   : lance un fichier du dépôt, une cible make, une commande, une action
  - reads / writes : redirections `< f`, `> f`, `>> f`
  - depends_on : prérequis make, `needs:` entre jobs
  - contains   : fichier → cible / job ; job → step

SÉCURITÉ : rien n'est exécuté. Pas de `make -n` (il exécute les `$(shell …)`),
YAML lu en mode sûr (`yaml.compose` + SafeLoader), Cargo.toml lu avec `tomllib`.
"""

from __future__ import annotations

import logging
import posixpath
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from tree_sitter import Node

from .files import RepoFile
from .model import FunctionNode, LangExtraction, StrLit
from .references import PathIndex
from .shell import (
    INTERPRETERS, PLACEHOLDER_PREFIX, SHELL_BUILTINS, ShellAnalyzer, ShellScope,
)
from .treesitter_common import line, parse_bytes, read_source, text, walk

logger = logging.getLogger(__name__)

MAKEFILE_NAMES = ("Makefile", "makefile", "GNUmakefile")
SHEBANG = re.compile(rb"^#![ \t]*\S*/(env[ \t]+)?(ba|da|z|k|a)?sh\b")
# Utilitaires POSIX courants : attribut is_stdlib des nœuds dep::cmd::
CORE_UTILS = {
    "cat", "cp", "mv", "rm", "mkdir", "rmdir", "ln", "ls", "chmod", "chown", "touch",
    "find", "grep", "egrep", "sed", "awk", "tr", "cut", "sort", "uniq", "head", "tail",
    "wc", "tee", "xargs", "basename", "dirname", "date", "sleep", "diff", "cmp",
    "install", "tar", "gzip", "gunzip", "sh", "bash", "env", "uname", "id", "which",
    "expr", "od", "printf", "realpath", "readlink", "stat", "dd", "patch",
}
# Valeurs par défaut des variables make les plus courantes
MAKE_DEFAULTS = {"MAKE": "make", "CC": "cc", "CXX": "c++", "SHELL": "/bin/sh",
                 "RM": "rm -f", "AR": "ar", "INSTALL": "install", "CPP": "cc -E"}
# Contextes GitHub contrôlés par un attaquant (titre d'issue, corps de PR…) :
# interpolés dans un `run:`, ils permettent une injection de commande
UNTRUSTED_CONTEXTS = (
    "github.event.issue", "github.event.pull_request", "github.event.comment",
    "github.event.review", "github.event.commits", "github.event.head_commit",
    "github.event.discussion", "github.event.pages", "github.head_ref",
)
SAFE_SUFFIXES = (".number", ".id", ".sha", "_at", ".merged", ".draft")
_GHA_EXPR = re.compile(r"\$\{\{(.*?)\}\}", re.S)
_MAKE_REF = re.compile(r"\$\(([^()$]+)\)|\$\{([^{}$]+)\}|\$([@<^*?%+|])")
_MAKE_SHELL = re.compile(r"\$\(shell[ \t]+((?:[^()]|\([^()]*\))*)\)")


def is_makefile(rel: str) -> bool:
    name = posixpath.basename(rel)
    return (name in MAKEFILE_NAMES or name.endswith((".mk", ".mak"))
            or name in ("Makefile.am", "Makefile.in"))


def is_workflow(rel: str) -> bool:
    return rel.startswith(".github/workflows/") and rel.endswith((".yml", ".yaml"))


def _placeholder(name: str) -> str:
    return f"{PLACEHOLDER_PREFIX}{re.sub(r'[^A-Za-z0-9]', '_', name)}__"


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


# --------------------------------------------------------------------------- #
# YAML avec numéros de ligne
# --------------------------------------------------------------------------- #

class _Map(dict):
    """dict qui retient la ligne de chaque clé et de chaque valeur."""
    def __init__(self):
        super().__init__()
        self.key_lines: dict[str, int] = {}
        self.value_lines: dict[str, int] = {}


class _Seq(list):
    def __init__(self):
        super().__init__()
        self.lines: list[int] = []


def _value_line(node: yaml.Node) -> int:
    # Bloc `run: |` : le contenu commence à la ligne suivante
    return node.start_mark.line + 1 + (1 if getattr(node, "style", None) in ("|", ">") else 0)


def _to_py(node: yaml.Node):
    """Nœud YAML → objets Python, scalaires gardés en texte brut.
    (yaml.safe_load convertirait la clé `on:` en booléen True !)"""
    if isinstance(node, yaml.MappingNode):
        out = _Map()
        for key_node, value_node in node.value:
            key = key_node.value if isinstance(key_node, yaml.ScalarNode) else str(key_node)
            out[key] = _to_py(value_node)
            out.key_lines[key] = key_node.start_mark.line + 1
            out.value_lines[key] = _value_line(value_node)
        return out
    if isinstance(node, yaml.SequenceNode):
        seq = _Seq()
        for item in node.value:
            seq.append(_to_py(item))
            seq.lines.append(item.start_mark.line + 1)
        return seq
    return node.value


def _names(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, str)]
    if isinstance(value, dict):
        return list(value)
    return []


def _has_write(permissions) -> bool:
    if isinstance(permissions, str):
        return "write" in permissions
    if isinstance(permissions, dict):
        return any(v == "write" for v in permissions.values())
    return False


def _scalars(value):
    """Toutes les chaînes contenues dans une valeur YAML."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _scalars(v)
    elif isinstance(value, list):
        for v in value:
            yield from _scalars(v)


def uses_untrusted_context(s: str) -> bool:
    for expr in _GHA_EXPR.findall(s):
        expr = expr.strip()
        if any(c in expr for c in UNTRUSTED_CONTEXTS) and not expr.endswith(SAFE_SUFFIXES):
            return True
    return False


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #

@dataclass
class _Makefile:
    rel: str
    targets: dict[str, str] = field(default_factory=dict)   # cible → ID BuildStep
    default: str | None = None


@dataclass
class _Pending:
    """Portée shell analysée, à résoudre une fois tous les Makefiles connus."""
    source: str                    # ID du nœud qui exécute ce code
    from_file: str                 # fichier de référence pour les chemins relatifs
    scope: ShellScope
    functions: dict[str, str]      # fonctions shell locales : nom → ID


class _BuildExtractor:
    def __init__(self, repo_root: Path, files: list[RepoFile]):
        self.root = repo_root
        self.files = files
        self.paths = {f.path for f in files}
        self.index = PathIndex(sorted(self.paths))
        self.ext = LangExtraction("build")
        self.shell = ShellAnalyzer()
        self.makefiles: dict[str, _Makefile] = {}
        self.pending: list[_Pending] = []

    def run(self) -> LangExtraction:
        for f in self.files:
            if f.is_binary:
                continue
            if is_makefile(f.path):
                self._makefile(f.path)
            elif is_workflow(f.path):
                self._workflow(f.path)
            elif self._is_shell_script(f):
                self._script(f.path)
            elif posixpath.basename(f.path) == "Cargo.toml":
                self._cargo_build_script(f.path)
        for p in self.pending:
            self._apply(p)
        return self.ext

    # --- utilitaires ---------------------------------------------------------
    def _file(self, literal: str | None, from_file: str) -> str | None:
        if not literal:
            return None
        found = self.index.resolve(literal, from_file)
        return found[0] if found else None

    def _cmd(self, source: str, name: str, lineno: int) -> None:
        base = posixpath.basename(name)
        dep = self.ext.add_dependency("cmd", base, base in CORE_UTILS)
        self.ext.add_edge(source, dep, "executes", lineno=lineno)

    def _is_shell_script(self, f: RepoFile) -> bool:
        if f.language == "shell":
            return True
        if f.language != "other":
            return False
        try:
            with open(self.root / f.path, "rb") as fh:
                return bool(SHEBANG.match(fh.read(128)))
        except OSError:
            return False

    # --- résolution d'une portée shell ---------------------------------------
    def _apply(self, p: _Pending) -> None:
        ext, results = self.ext, []
        for cmd in p.scope.commands:
            used: set[int] = set()
            name, args = cmd.name, cmd.args
            if name in p.functions:
                results.append((p.functions[name], "scope"))
            elif name in (".", "source"):
                target = self._file(args[0] if args else None, p.from_file)
                if target:
                    ext.add_edge(p.source, target, "imports", lineno=cmd.lineno)
                    used.add(0)
            elif name in SHELL_BUILTINS:
                pass
            elif name in ("make", "gmake"):
                self._make_call(p.source, p.from_file, args, cmd.lineno)
            elif posixpath.basename(name) in INTERPRETERS:
                # `sh ./build.sh`, `python scripts/x.py` → le fichier est exécuté
                pos = next((i for i, a in enumerate(args)
                            if a is not None and not a.startswith("-")), None)
                target = None if "-m" in args or "-c" in args or pos is None \
                    else self._file(args[pos], p.from_file)
                if target:
                    ext.add_edge(p.source, target, "executes", lineno=cmd.lineno,
                                 via=posixpath.basename(name))
                    used.add(pos)
                else:
                    self._cmd(p.source, name, cmd.lineno)
            elif "/" in name:
                # `./configure`, `build-aux/x.sh`, `/usr/bin/xz`
                target = self._file(name, p.from_file)
                if target:
                    ext.add_edge(p.source, target, "executes", lineno=cmd.lineno)
                else:
                    self._cmd(p.source, name, cmd.lineno)
            else:
                self._cmd(p.source, name, cmd.lineno)
            for i, a in enumerate(args):
                if i not in used and a and PLACEHOLDER_PREFIX not in a:
                    ext.strings.append((p.source, p.from_file, StrLit(a, cmd.lineno)))
        for kind, items in (("reads", p.scope.reads), ("writes", p.scope.writes)):
            for path, lineno in items:
                target = self._file(path, p.from_file)
                if target:
                    ext.add_edge(p.source, target, kind, lineno=lineno)
        ext.record_calls(p.source, results + [None] * p.scope.n_dynamic_commands)
        ext.bump_attrs(p.source, n_eval=p.scope.n_eval,
                       n_pipe_to_shell=p.scope.n_pipe_to_shell,
                       n_dynamic_commands=p.scope.n_dynamic_commands)

    def _make_call(self, source: str, from_file: str, args: list[str | None],
                   lineno: int) -> None:
        """`make -C sub -f build.mk cible1 cible2` → arêtes executes vers les cibles."""
        directory, makefile, targets, i = posixpath.dirname(from_file), None, [], 0
        while i < len(args):
            a = args[i]
            if a is None:
                pass
            elif a in ("-C", "--directory") and i + 1 < len(args):
                directory, i = posixpath.join(directory, args[i + 1] or ""), i + 1
            elif a.startswith("-C") and len(a) > 2:
                directory = posixpath.join(directory, a[2:])
            elif a in ("-f", "--file", "--makefile") and i + 1 < len(args):
                makefile, i = args[i + 1], i + 1
            elif not a.startswith("-") and "=" not in a:
                targets.append(a)
            i += 1
        candidates = []
        for d in dict.fromkeys([directory, ""]):  # dossier courant, puis racine
            d = posixpath.normpath(d) if d else ""
            d = "" if d == "." else d
            names = [makefile] if makefile else list(MAKEFILE_NAMES)
            candidates += [posixpath.join(d, n) if d else n for n in names if n]
        make = next((self.makefiles[c] for c in candidates if c in self.makefiles), None)
        if make is None:
            self._cmd(source, "make", lineno)
            return
        goals = targets or ([make.default] if make.default else [])
        for goal in goals:
            self.ext.add_edge(source, make.targets.get(goal, make.rel), "executes",
                              lineno=lineno)
        if not goals:
            self.ext.add_edge(source, make.rel, "executes", lineno=lineno)

    # --- scripts shell --------------------------------------------------------
    def _script(self, rel: str) -> None:
        data = read_source(self.root, rel)
        if data is None:
            return
        analysis = self.shell.analyze(data)
        self.ext.parse_errors[rel] = analysis.has_error
        local = {name: f"{rel}::{name}" for name in analysis.functions}
        for name, fn in analysis.functions.items():
            self.ext.functions.append(FunctionNode(
                file=rel, qualname=name, language="shell", lineno=fn.lineno,
                end_lineno=fn.end_lineno, is_method=False, n_calls=len(fn.scope.commands)))
            self.pending.append(_Pending(local[name], rel, fn.scope, local))
        self.pending.append(_Pending(rel, rel, analysis.top, local))

    # --- Makefiles -----------------------------------------------------------
    def _makefile(self, rel: str) -> None:
        data = read_source(self.root, rel)
        if data is None:
            return
        root = parse_bytes(data, "make")
        self.ext.parse_errors[rel] = root.has_error
        make = _Makefile(rel)
        self.makefiles[rel] = make
        variables = dict(MAKE_DEFAULTS)
        rules: list[Node] = []
        includes: list[Node] = []
        file_scope = ShellScope()

        def on_node(n: Node) -> bool:
            if n.type == "variable_assignment":
                name = n.child_by_field_name("name")
                value = n.child_by_field_name("value")
                op = "".join(text(c) for c in n.children if not c.is_named).strip()
                raw = text(value).strip() if value is not None else ""
                if name is not None:
                    key = text(name).strip()
                    if op == "+=" and key in variables:
                        variables[key] += " " + raw
                    elif op == "?=":
                        variables.setdefault(key, raw)
                    elif op == "!=":   # affectation par commande shell, à la lecture !
                        file_scope.merge(self.shell.analyze(raw.encode(),
                                                            base_line=line(n)).top)
                    else:
                        variables[key] = raw
                for m in _MAKE_SHELL.finditer(raw):   # $(shell …) : exécuté à la lecture
                    file_scope.merge(self.shell.analyze(m.group(1).encode(),
                                                        base_line=line(n)).top)
                return False
            if n.type == "rule":
                rules.append(n)
                return False
            if n.type == "include_directive":
                includes.append(n)
                return False
            return True
        walk([root], set(), on_node)

        def expand(s: str, auto: dict[str, str] | None = None) -> str:
            s = s.replace("$$", "\x00")
            for _ in range(8):  # références imbriquées : $($(ARCH)_FLAGS)
                def sub(m: re.Match) -> str:
                    name = m.group(1) or m.group(2)
                    if name is not None:
                        name = name.strip()
                        if name in variables:
                            return variables[name].replace("$$", "\x00")
                        return _placeholder(name)  # fonction make ou variable inconnue
                    return (auto or {}).get(m.group(3)) or _placeholder(m.group(3))
                new = _MAKE_REF.sub(sub, s)
                if new == s:
                    break
                s = new
            return s.replace("\x00", "$")

        for inc in includes:
            for w in inc.named_children:
                for word in text(w).split():
                    target = self._file(expand(word), rel)
                    if target:
                        self.ext.add_import(rel, target, line(inc))

        prerequisites: dict[str, list[str]] = {}
        for rule in rules:
            targets_node = next((c for c in rule.named_children if c.type == "targets"), None)
            if targets_node is None:
                continue
            targets = expand(text(targets_node)).split()
            prereq_nodes = [c for c in rule.named_children if c.type == "prerequisites"]
            prereqs = [p for c in prereq_nodes for p in expand(text(c)).split()]
            recipe = next((c for c in rule.named_children if c.type == "recipe"), None)
            for target in targets:
                if target.startswith(".") and target[1:].isupper():
                    continue  # .PHONY, .SUFFIXES… : cibles spéciales
                sid = f"{rel}::{target}"
                if sid not in self.ext.extra_nodes:
                    self.ext.add_node(sid, "BuildStep", tool="make", file=rel,
                                      target=target, lineno=line(rule))
                    self.ext.add_edge(rel, sid, "contains")
                    make.targets[target] = sid
                    if make.default is None and not target.startswith(".") \
                            and "%" not in target:
                        make.default = target
                prerequisites.setdefault(target, []).extend(prereqs)
                if recipe is None:
                    continue
                auto = {"@": target, "<": prereqs[0] if prereqs else "",
                        "^": " ".join(prereqs), "+": " ".join(prereqs)}
                scope = ShellScope()
                for recipe_line in (c for c in recipe.named_children
                                    if c.type == "recipe_line"):
                    code = re.sub(r"\\\n\s*", " ", text(recipe_line)).lstrip(" \t@+-")
                    scope.merge(self.shell.analyze(expand(code, auto).encode(),
                                                   base_line=line(recipe_line)).top)
                self.pending.append(_Pending(sid, rel, scope, {}))

        for target, prereqs in prerequisites.items():
            sid = make.targets.get(target)
            if sid is None:
                continue
            for p in prereqs:
                dep = make.targets.get(p) or self._file(p, rel)
                if dep:
                    self.ext.add_edge(sid, dep, "depends_on")
        self.pending.append(_Pending(rel, rel, file_scope, {}))

    # --- GitHub Actions --------------------------------------------------------
    def _workflow(self, rel: str) -> None:
        data = read_source(self.root, rel)
        if data is None:
            return
        try:
            node = yaml.compose(data.decode("utf-8", "replace"), Loader=yaml.SafeLoader)
        except yaml.YAMLError as exc:
            logger.warning("Workflow YAML invalide (%s) : %s", type(exc).__name__, rel)
            self.ext.parse_errors[rel] = True
            return
        wf = _to_py(node) if node is not None else None
        self.ext.parse_errors[rel] = not isinstance(wf, dict)
        if not isinstance(wf, dict):
            return
        triggers = sorted(_names(wf.get("on")))
        wf_write = _has_write(wf.get("permissions"))
        jobs = wf.get("jobs")
        if not isinstance(jobs, _Map):
            return
        for job_id, job in jobs.items():
            if not isinstance(job, _Map):
                continue
            jid = f"{rel}::{job_id}"
            steps = job.get("steps") if isinstance(job.get("steps"), _Seq) else _Seq()
            self.ext.add_node(
                jid, "CIJob", file=rel, job=job_id, lineno=jobs.key_lines[job_id],
                runs_on=" ".join(_names(job.get("runs-on"))),
                triggers=",".join(triggers),
                trigger_pull_request_target="pull_request_target" in triggers,
                permissions_write=wf_write or _has_write(job.get("permissions")),
                n_steps=len(steps))
            self.ext.add_edge(rel, jid, "contains")
            for need in _names(job.get("needs")):
                self.ext.add_edge(jid, f"{rel}::{need}", "depends_on")
            if isinstance(job.get("uses"), str):   # workflow réutilisable
                self._uses(jid, job["uses"], job.value_lines["uses"])
            self._steps(rel, job_id, jid, job, steps, wf)

    def _steps(self, rel: str, job_id: str, jid: str, job: _Map, steps: _Seq,
               wf: _Map) -> None:
        names = [_slug(s.get("name", "")) for s in steps if isinstance(s, dict)]
        seen: set[str] = set()
        for i, step in enumerate(steps, start=1):
            if not isinstance(step, _Map):
                continue
            # ID stable : `id:` du step, sinon son nom, sinon son numéro
            slug = step.get("id") if isinstance(step.get("id"), str) else None
            if not slug:
                name = _slug(step.get("name", "")) if isinstance(step.get("name"), str) else ""
                slug = name if name and names.count(name) == 1 else f"step{i}"
            if slug in seen:
                slug = f"{slug}-{i}"
            seen.add(slug)
            sid = f"{jid}/{slug}"
            run = step.get("run") if isinstance(step.get("run"), str) else None
            uses = step.get("uses") if isinstance(step.get("uses"), str) else ""
            self.ext.add_node(
                sid, "BuildStep", tool="github-actions", file=rel, job=job_id,
                target=slug, lineno=steps.lines[i - 1], uses=uses,
                untrusted_input_in_run=bool(run and uses_untrusted_context(run)))
            self.ext.add_edge(jid, sid, "contains")
            if uses:
                self._uses(sid, uses, step.value_lines["uses"])
            if run is not None and self._is_posix_shell(step, job, wf):
                code = _GHA_EXPR.sub(_placeholder("EXPR"), run)
                scope = self.shell.analyze(code.encode(),
                                           base_line=step.value_lines["run"]).top
                self.pending.append(_Pending(sid, "", scope, {}))
            for value in _scalars(step.get("with")):
                self.ext.strings.append((sid, "", StrLit(value, step.key_lines.get(
                    "with", steps.lines[i - 1]))))

    @staticmethod
    def _is_posix_shell(step: _Map, job: _Map, wf: _Map) -> bool:
        shell = step.get("shell")
        for container in (job, wf):
            if shell is None:
                defaults = container.get("defaults")
                run_defaults = defaults.get("run") if isinstance(defaults, dict) else None
                shell = run_defaults.get("shell") if isinstance(run_defaults, dict) else None
        return shell is None or (isinstance(shell, str) and shell.split()[0] in ("bash", "sh"))

    def _uses(self, source: str, uses: str, lineno: int) -> None:
        uses = uses.strip()
        if uses.startswith("./"):   # action ou workflow local au dépôt
            path = posixpath.normpath(uses[2:])
            for candidate in (path, f"{path}/action.yml", f"{path}/action.yaml"):
                if candidate in self.paths:
                    self.ext.add_edge(source, candidate, "executes", lineno=lineno)
                    return
            return
        if uses.startswith("docker://"):
            dep = self.ext.add_dependency("docker", uses[len("docker://"):], False)
            self.ext.add_edge(source, dep, "executes", lineno=lineno)
            return
        name, _, ref = uses.partition("@")
        # Épinglé par hash de commit = immuable ; par tag = modifiable par l'auteur
        pinned = bool(re.fullmatch(r"[0-9a-f]{40}", ref))
        dep = self.ext.add_dependency("gha", name, name.split("/")[0] in ("actions", "github"))
        self.ext.add_edge(source, dep, "executes", lineno=lineno, ref=ref, pinned=pinned)

    # --- build.rs (Cargo) ------------------------------------------------------
    def _cargo_build_script(self, rel: str) -> None:
        """`build.rs` est compilé puis EXÉCUTÉ par `cargo build`, avant le crate."""
        try:
            package = tomllib.loads((self.root / rel).read_text(encoding="utf-8")).get(
                "package", {})
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            return
        build = package.get("build") if isinstance(package, dict) else None
        if build is False:
            return
        directory = posixpath.dirname(rel)
        script = posixpath.normpath(posixpath.join(directory, build)) \
            if isinstance(build, str) else posixpath.join(directory, "build.rs")
        if script not in self.paths:
            return
        sid = f"{rel}::build"
        self.ext.add_node(sid, "BuildStep", tool="cargo", file=rel, target="build", lineno=1)
        self.ext.add_edge(rel, sid, "contains")
        self.ext.add_edge(sid, script, "executes")
        self.ext.add_edge(sid, f"{script}::main", "executes")


def extract_build(repo_root: str | Path, files: list[RepoFile]) -> LangExtraction:
    return _BuildExtractor(Path(repo_root).resolve(), files).run()

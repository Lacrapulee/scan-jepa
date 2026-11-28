"""Extraction Rust via tree-sitter : fonctions, appels, mod/use, Cargo.toml, chaînes.

Organisation d'un projet Rust (à connaître pour résoudre les appels) :
  - un *crate* est décrit par un `Cargo.toml` ; ses sources sont dans `src/` ;
  - `src/lib.rs` (ou `main.rs`) est la racine de l'arbre des modules ;
  - `mod engine;` déclare un sous-module, rangé dans `engine.rs` ou `engine/mod.rs` ;
  - `use crate::engine::Engine;` donne un nom court à un chemin de module.
Le chemin complet d'une fonction est donc (crate, modules…, [Type], nom), par
exemple (mini_engine, engine, Engine, new) pour `Engine::new` dans `src/engine.rs`.

Cas important pour la sécurité : `include_bytes!("x.bin")` / `include_str!` INTÈGRENT
un fichier dans le binaire à la compilation. Ces références portent `embeds=True`.

Limites : les appels de méthode sur une variable (`x.run()`) ne sont pas résolus
(il faudrait connaître le type de `x`) ; les appels à l'intérieur d'une macro sont
retrouvés par motif (`nom(` …), car tree-sitter n'analyse pas le contenu des macros.
"""

from __future__ import annotations

import logging
import posixpath
import tomllib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from tree_sitter import Node

from .model import FunctionNode, LangExtraction, RawCall, StrLit
from .treesitter_common import (
    Ctx, TSFunction, add_or_merge, end_line, line, parse_file, path_segments, pick,
    string_value, text, walk,
)

logger = logging.getLogger(__name__)

STD_CRATES = {"std", "core", "alloc", "proc_macro", "test"}
INCLUDE_MACROS = {"include_bytes", "include_str", "include"}
ITEM_TYPES = {"function_item", "impl_item", "trait_item", "mod_item"}
STRING_TYPES = {"string_literal", "raw_string_literal"}


def _crate_name(name: str) -> str:
    return name.replace("-", "_")


# --------------------------------------------------------------------------- #
# Crates et modules
# --------------------------------------------------------------------------- #

@dataclass
class _Crate:
    name: str
    dir: str               # dossier du Cargo.toml ("" si à la racine)
    cargo_toml: str
    deps: set[str]         # dépendances externes (noms normalisés)


@dataclass
class _RustFile:
    rel: str
    crate: str
    modpath: tuple[str, ...]
    deps: set[str]
    uses: dict[str, list[str]] = field(default_factory=dict)  # nom local → chemin
    globs: list[list[str]] = field(default_factory=list)       # `use a::b::*`
    mod_decls: list[tuple[tuple[str, ...], str, int]] = field(default_factory=list)
    use_lines: list[tuple[list[str], int]] = field(default_factory=list)


def _read_cargo(repo_root: Path, rel: str, ext: LangExtraction,
                workspace: set[str]) -> _Crate | None:
    try:
        data = tomllib.loads((repo_root / rel).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        logger.warning("Cargo.toml illisible (%s) : %s", type(exc).__name__, rel)
        return None
    tables = [data.get(k, {}) for k in ("dependencies", "dev-dependencies",
                                        "build-dependencies")]
    tables.append(data.get("workspace", {}).get("dependencies", {}))
    for target in data.get("target", {}).values():
        if isinstance(target, dict):
            tables += [target.get(k, {}) for k in ("dependencies", "dev-dependencies",
                                                   "build-dependencies")]
    deps: dict[str, bool] = {}  # nom → est-ce un crate du dépôt (dépendance `path`) ?
    for table in tables:
        if isinstance(table, dict):
            for name, spec in table.items():
                internal = isinstance(spec, dict) and "path" in spec
                deps[_crate_name(name)] = deps.get(_crate_name(name), False) or internal
    for name, internal in sorted(deps.items()):
        if not internal and name not in workspace:
            ext.add_import(rel, ext.add_dependency("rs", name, False), 1)
    package = data.get("package")
    if not isinstance(package, dict) or "name" not in package:
        return None  # Cargo.toml de workspace sans paquet
    return _Crate(_crate_name(package["name"]), posixpath.dirname(rel), rel,
                  {n for n, internal in deps.items() if not internal})


def _module_path(rel: str, crate_dir: str) -> tuple[str, ...]:
    """Chemin de module d'un fichier dans son crate.

    src/lib.rs → () ; src/engine.rs → ("engine",) ; src/a/mod.rs → ("a",) ;
    src/bin/tool.rs, tests/it.rs, build.rs → () (chacun est une racine).
    """
    inner = rel[len(crate_dir) + 1:] if crate_dir else rel
    parts = inner[:-3].split("/")
    if parts[0] == "src":
        parts = parts[1:]
        if parts and parts[0] == "bin":
            parts = parts[1:]
            parts = [] if len(parts) <= 1 else parts[1:]
    elif parts[0] in ("tests", "examples", "benches"):
        parts = parts[1:]
        parts = [] if len(parts) <= 1 else parts
    elif len(parts) == 1:
        parts = []  # build.rs
    if parts and parts[-1] == "mod":
        parts = parts[:-1]
    if parts in (["lib"], ["main"]):
        parts = []
    return tuple(parts)


# --------------------------------------------------------------------------- #
# Parcours d'un fichier
# --------------------------------------------------------------------------- #

def _classify_call(func: Node | None) -> RawCall:
    if func is None:
        return RawCall("dynamic", "")
    t = func.type
    if t == "generic_function":  # f::<T>(…)
        return _classify_call(func.child_by_field_name("function"))
    if t == "identifier":
        return RawCall("name", text(func))
    if t == "scoped_identifier":
        raw = text(func)
        if raw.startswith("<"):  # <T as Trait>::f : appel qualifié par trait
            return RawCall("dynamic", raw[:80])
        return RawCall("path", ".".join(path_segments(raw)))
    if t == "field_expression":
        value = func.child_by_field_name("value")
        field_node = func.child_by_field_name("field")
        name = text(field_node) if field_node is not None else ""
        if value is not None and value.type == "self":
            return RawCall("self", name)
        return RawCall("method", name)
    return RawCall("dynamic", text(func)[:80])


def _scan_token_tree(tt: Node, calls: list[RawCall], strings: list[StrLit]) -> None:
    """Le contenu d'une macro est une suite de jetons bruts. On y retrouve les
    appels par motif : `nom (`, `a::b (`, `x.m (`, `self.m (`."""
    children = tt.children
    for i, c in enumerate(children):
        if c.type == "token_tree":
            prev = children[i - 1] if i > 0 else None
            if (prev is not None and prev.type == "identifier"
                    and text(c).startswith("(")):
                segs = [text(prev)]
                j = i - 2
                while (j >= 1 and children[j].type == "::"
                       and children[j - 1].type == "identifier"):
                    segs.insert(0, text(children[j - 1]))
                    j -= 2
                before = children[j] if j >= 0 else None
                if before is not None and before.type == ".":
                    owner = children[j - 1] if j >= 1 else None
                    is_self = owner is not None and text(owner) == "self"
                    calls.append(RawCall("self" if is_self else "method", segs[-1]))
                elif len(segs) > 1:
                    calls.append(RawCall("path", ".".join(segs)))
                else:
                    calls.append(RawCall("name", segs[0]))
            _scan_token_tree(c, calls, strings)
        elif c.type in STRING_TYPES:
            value = string_value(c)
            if value is not None:
                strings.append(StrLit(value, line(c)))


def _scan(nodes: list[Node], calls: list[RawCall], strings: list[StrLit]) -> None:
    def on_node(n: Node) -> bool:
        t = n.type
        if t == "call_expression":
            calls.append(_classify_call(n.child_by_field_name("function")))
        elif t == "macro_invocation":
            macro = n.child_by_field_name("macro")
            name = path_segments(text(macro))[-1] if macro is not None else ""
            if name in INCLUDE_MACROS:
                for tt in n.named_children:
                    for s in tt.named_children if tt.type == "token_tree" else []:
                        if s.type in STRING_TYPES:
                            value = string_value(s)
                            if value is not None:
                                strings.append(StrLit(value, line(s), embeds=True))
                return False
        elif t == "token_tree":
            _scan_token_tree(n, calls, strings)
            return False
        elif t in STRING_TYPES:
            value = string_value(n)
            if value is not None:
                strings.append(StrLit(value, line(n)))
            return False
        return True
    walk(nodes, ITEM_TYPES, on_node)


def _parse_use(node: Node | None, prefix: list[str], info: _RustFile, lineno: int) -> None:
    """`use a::{b, c as d, e::*}` → uses = {b: [a,b], d: [a,c]}, globs = [[a,e]]."""
    if node is None:
        return
    t = node.type
    if t in ("identifier", "crate", "super", "self"):
        name = text(node)
        if name == "self" and prefix:      # use a::b::{self}
            info.uses[prefix[-1]] = list(prefix)
        else:
            info.uses[name] = prefix + [name]
        info.use_lines.append((info.uses.get(name, prefix), lineno))
    elif t == "scoped_identifier":
        segs = prefix + path_segments(text(node))
        if segs[-1] == "self":
            segs = segs[:-1]
        info.uses[segs[-1]] = segs
        info.use_lines.append((segs, lineno))
    elif t == "use_as_clause":
        path = node.child_by_field_name("path")
        alias = node.child_by_field_name("alias")
        if path is not None and alias is not None:
            segs = prefix + path_segments(text(path))
            info.uses[text(alias)] = segs
            info.use_lines.append((segs, lineno))
    elif t == "scoped_use_list":
        path = node.child_by_field_name("path")
        segs = prefix + (path_segments(text(path)) if path is not None else [])
        _parse_use(node.child_by_field_name("list"), segs, info, lineno)
    elif t == "use_list":
        for c in node.named_children:
            _parse_use(c, prefix, info, lineno)
    elif t == "use_wildcard":
        segs = prefix + path_segments(text(node).rstrip("*"))
        info.globs.append(segs)
        info.use_lines.append((segs, lineno))


class _FileVisitor:
    def __init__(self, info: _RustFile):
        self.info = info
        self.functions: dict[str, TSFunction] = {}
        self.file_calls: list[RawCall] = []
        self.file_strings: list[StrLit] = []

    def visit(self, node: Node, scope: list[str], mods: list[str],
              impl_type: str | None, items_only: bool = False) -> None:
        """items_only : dans un corps de fonction, on ne regarde que les
        définitions imbriquées (le reste est déjà collecté par la fonction)."""
        for child in node.named_children:
            t = child.type
            if t == "function_item":
                self._add_function(child, scope, mods, impl_type)
            elif t == "impl_item":
                type_node = child.child_by_field_name("type")
                body = child.child_by_field_name("body")
                if type_node is not None and body is not None:
                    segs = path_segments(text(type_node)) or ["?"]
                    self.visit(body, scope + [segs[-1]], mods, segs[-1])
            elif t == "trait_item":
                name = child.child_by_field_name("name")
                body = child.child_by_field_name("body")
                if name is not None and body is not None:
                    self.visit(body, scope + [text(name)], mods, text(name))
            elif t == "mod_item":
                name = text(child.child_by_field_name("name"))
                body = child.child_by_field_name("body")
                if body is None:      # `mod engine;` → fichier séparé
                    self.info.mod_decls.append((tuple(mods), name, line(child)))
                else:                 # `mod engine { … }` → module inline
                    self.visit(body, scope + [name], mods + [name], None)
            elif t == "use_declaration":
                _parse_use(child.child_by_field_name("argument"), [], self.info, line(child))
            elif t == "declaration_list":
                self.visit(child, scope, mods, impl_type, items_only)
            elif not items_only and t not in ("line_comment", "block_comment",
                                               "attribute_item", "inner_attribute_item"):
                # const/static, macros au niveau module… → attribués au fichier
                _scan([child], self.file_calls, self.file_strings)

    def _add_function(self, node: Node, scope: list[str], mods: list[str],
                      impl_type: str | None) -> None:
        name = text(node.child_by_field_name("name"))
        qual_parts = scope + [name]
        modifiers = [c for c in node.children if c.type == "function_modifiers"]
        fn = TSFunction(
            node=FunctionNode(
                file=self.info.rel,
                qualname=".".join(qual_parts),
                language="rust",
                lineno=line(node),
                end_lineno=end_line(node),
                is_method=impl_type is not None,
                is_async=any("async" in text(m) for m in modifiers),
            ),
            ctx=Ctx(file=self.info.rel, scope=tuple(scope), class_qual=impl_type,
                    mods=tuple(mods), fn_qual=".".join(qual_parts)),
        )
        body = node.child_by_field_name("body")
        if body is not None:
            _scan(body.named_children, fn.calls, fn.strings)
        fn = add_or_merge(self.functions, fn)
        if body is not None:
            # Fonctions / impl imbriquées dans le corps
            self.visit(body, qual_parts, mods, None, items_only=True)


# --------------------------------------------------------------------------- #
# Résolution
# --------------------------------------------------------------------------- #

class _Resolver:
    def __init__(self, functions: list[TSFunction], files: dict[str, _RustFile],
                 crates: set[str], modules: dict[tuple, list[str]]):
        self.files = files
        self.crates = crates
        self.modules = modules
        self.full: dict[tuple, list[TSFunction]] = defaultdict(list)
        self.by_type: dict[tuple, list[TSFunction]] = defaultdict(list)
        self.free_by_name: dict[tuple, list[TSFunction]] = defaultdict(list)
        for f in functions:
            info = files[f.node.file]
            parts = tuple(f.node.qualname.split("."))
            self.full[(info.crate, info.modpath + parts)].append(f)
            if f.ctx.class_qual:
                self.by_type[(info.crate, f.ctx.class_qual, parts[-1])].append(f)
            else:
                self.free_by_name[(info.crate, parts[-1])].append(f)

    def absolutize(self, segs: list[str], info: _RustFile,
                   module: tuple[str, ...]) -> tuple[str, tuple[str, ...]] | None:
        """Chemin explicite (crate::, self::, super::, autre crate du dépôt)."""
        if not segs:
            return None
        first = segs[0]
        if first == "crate":
            return info.crate, tuple(segs[1:])
        if first == "self":
            return info.crate, module + tuple(segs[1:])
        if first == "super":
            m, i = list(module), 0
            while i < len(segs) and segs[i] == "super":
                m, i = m[:-1], i + 1
            return info.crate, tuple(m) + tuple(segs[i:])
        # Autre crate du dépôt — ou le crate lui-même, désigné par son nom depuis
        # ses propres binaires / tests (`use mon_crate::x` dans tests/it.rs)
        if first in self.crates:
            return first, tuple(segs[1:])
        return None

    def _candidates(self, segs: list[str], info: _RustFile,
                    module: tuple[str, ...]) -> list[tuple[str, tuple[str, ...]]]:
        """Chemins absolus possibles pour un chemin écrit dans le code."""
        absolute = self.absolutize(segs, info, module)
        if absolute:
            return [absolute]
        out = []
        if segs[0] in info.uses:
            mapped = info.uses[segs[0]] + segs[1:]
            absolute = self.absolutize(mapped, info, module)
            out += [absolute] if absolute else [(info.crate, module + tuple(mapped)),
                                                (info.crate, tuple(mapped))]
        out.append((info.crate, module + tuple(segs)))
        return out

    def _lookup(self, keys, file: str) -> TSFunction | None:
        for key in keys:
            f = pick(self.full.get(key), file)
            if f:
                return f
        return None

    def resolve(self, ctx: Ctx, call: RawCall) -> tuple[str, str] | None:
        info = self.files[ctx.file]
        module = info.modpath + ctx.mods
        if call.kind == "self":
            if ctx.class_qual:
                f = pick(self.by_type.get((info.crate, ctx.class_qual, call.target)), ctx.file)
                return (f.node.id, "scope") if f else None
            return None
        if call.kind == "name":
            name = call.target
            keys = []
            if ctx.fn_qual:   # fonction imbriquée dans la fonction appelante
                keys.append((info.crate, info.modpath + tuple(ctx.fn_qual.split(".")) + (name,)))
            keys.append((info.crate, module + (name,)))
            if name in info.uses:
                keys += self._candidates([name], info, module)
            for glob in info.globs:
                absolute = self.absolutize(glob, info, module)
                keys.append((absolute[0], absolute[1] + (name,)) if absolute
                            else (info.crate, module + tuple(glob) + (name,)))
            f = self._lookup(keys, ctx.file)
            if f:
                return f.node.id, "scope"
            cands = self.free_by_name.get((info.crate, name), [])
            if len(cands) == 1:
                return cands[0].node.id, "unique_name"
            return None
        if call.kind == "path":
            segs = call.target.split(".")
            if segs[0] == "Self" and ctx.class_qual and len(segs) == 2:
                f = pick(self.by_type.get((info.crate, ctx.class_qual, segs[1])), ctx.file)
                return (f.node.id, "scope") if f else None
            f = self._lookup(self._candidates(segs, info, module), ctx.file)
            if f:
                return f.node.id, "scope"
            if len(segs) >= 2:  # `Type::f` où Type est défini ailleurs dans le crate
                f = pick(self.by_type.get((info.crate, segs[-2], segs[-1])), ctx.file)
                if f:
                    return f.node.id, "scope"
            return None
        return None  # "method", "dynamic"

    # --- imports ------------------------------------------------------------
    def module_file(self, crate: str, path: tuple[str, ...]) -> str | None:
        """Fichier du plus long préfixe de `path` qui est un module connu."""
        for k in range(len(path), -1, -1):
            files = self.modules.get((crate, path[:k]))
            if files:
                return files[0]
        return None

    def resolve_use(self, segs: list[str], info: _RustFile,
                    ext: LangExtraction) -> str | None:
        absolute = self.absolutize(segs, info, info.modpath)
        if absolute:
            return self.module_file(*absolute)
        first = segs[0]
        if (info.crate, info.modpath + (first,)) in self.modules:   # relatif (2018)
            return self.module_file(info.crate, info.modpath + tuple(segs))
        if first in STD_CRATES:
            return ext.add_dependency("rs", first, True)
        if first in info.deps:
            return ext.add_dependency("rs", first, False)
        if (info.crate, (first,)) in self.modules:                  # depuis la racine
            return self.module_file(info.crate, tuple(segs))
        return None


def _mod_decl_target(rel: str, modpath: tuple[str, ...], inline: tuple[str, ...],
                     name: str, paths: set[str]) -> str | None:
    """`mod engine;` dans src/lib.rs → src/engine.rs ou src/engine/mod.rs."""
    directory = posixpath.dirname(rel)
    stem = posixpath.basename(rel)[:-3]
    base = directory if (stem in ("mod", "lib", "main") or not modpath) \
        else posixpath.join(directory, stem)
    base = posixpath.join(base, *inline) if inline else base
    for candidate in (posixpath.join(base, f"{name}.rs"),
                      posixpath.join(base, name, "mod.rs")):
        if candidate in paths:
            return candidate
    return None


def extract_rust(repo_root: str | Path, repo_paths: list[str]) -> LangExtraction:
    repo_root = Path(repo_root).resolve()
    ext = LangExtraction("rust")
    path_set = set(repo_paths)

    # 1) Crates : on lit d'abord tous les noms de paquets (pour reconnaître les
    #    dépendances internes au dépôt), puis les Cargo.toml en détail.
    cargo_files = [p for p in repo_paths if posixpath.basename(p) == "Cargo.toml"]
    workspace: set[str] = set()
    for rel in cargo_files:
        try:
            pkg = tomllib.loads((repo_root / rel).read_text(encoding="utf-8")).get("package")
            if isinstance(pkg, dict) and "name" in pkg:
                workspace.add(_crate_name(pkg["name"]))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            pass
    crates = [c for rel in cargo_files if (c := _read_cargo(repo_root, rel, ext, workspace))]
    crates.sort(key=lambda c: len(c.dir), reverse=True)  # le plus profond d'abord

    # 2) Fichiers .rs
    files: dict[str, _RustFile] = {}
    visitors: list[_FileVisitor] = []
    for rel in repo_paths:
        if not rel.endswith(".rs"):
            continue
        crate = next((c for c in crates
                      if not c.dir or rel.startswith(c.dir + "/")), None)
        if crate is None:  # fichier hors de tout crate : isolé
            info = _RustFile(rel, f"file:{rel}", (), set())
        else:
            info = _RustFile(rel, crate.name, _module_path(rel, crate.dir), crate.deps)
        root = parse_file(repo_root, rel, "rust")
        if root is None:
            continue
        ext.parse_errors[rel] = root.has_error
        files[rel] = info
        visitor = _FileVisitor(info)
        visitor.visit(root, [], [], None)
        visitors.append(visitor)

    modules: dict[tuple, list[str]] = defaultdict(list)
    for info in files.values():
        modules[(info.crate, info.modpath)].append(info.rel)
    for key in modules:
        # Plusieurs racines au même chemin (lib.rs, main.rs, tests/x.rs…) :
        # la bibliothèque (lib.rs) est celle que les autres fichiers importent
        modules[key].sort(key=lambda p: (not p.endswith("src/lib.rs"), p))
    functions = [f for v in visitors for f in v.functions.values()]
    resolver = _Resolver(functions, files, workspace, modules)

    # 3) Appels et chaînes
    for fn in functions:
        fn.node.n_calls = len(fn.calls)
        ext.functions.append(fn.node)
        ext.record_calls(fn.node.id, [resolver.resolve(fn.ctx, c) for c in fn.calls])
        ext.strings.extend((fn.node.id, fn.node.file, s) for s in fn.strings)
    for v in visitors:
        ctx = Ctx(file=v.info.rel)
        ext.record_calls(v.info.rel, [resolver.resolve(ctx, c) for c in v.file_calls])
        ext.strings.extend((v.info.rel, v.info.rel, s) for s in v.file_strings)

    # 4) Imports : `mod x;` et `use …`
    for info in files.values():
        for inline, name, lineno in info.mod_decls:
            target = _mod_decl_target(info.rel, info.modpath, inline, name, path_set)
            if target is None:
                ext.unresolved_imports += 1
            else:
                ext.add_import(info.rel, target, lineno)
        for segs, lineno in info.use_lines:
            target = resolver.resolve_use(segs, info, ext) if segs else None
            if target is None:
                ext.unresolved_imports += 1
            else:
                ext.add_import(info.rel, target, lineno)
    return ext

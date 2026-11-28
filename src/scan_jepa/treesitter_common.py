"""Socle commun aux extracteurs tree-sitter (Rust, C, C++ ; shell à l'étape 3b).

tree-sitter est l'équivalent de `ast`, mais pour presque tous les langages : une
grammaire par langage, et un arbre de même forme en sortie. Il est tolérant aux
erreurs : un fichier mal formé donne quand même un arbre (avec des nœuds ERROR),
on peut donc toujours en extraire ce qui est lisible.

Comme `ast`, tree-sitter ne fait que LIRE le texte : rien n'est jamais exécuté.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

import tree_sitter_bash
import tree_sitter_c
import tree_sitter_cpp
import tree_sitter_make
import tree_sitter_rust
from tree_sitter import Language, Node, Parser

from .model import FunctionNode, RawCall, StrLit

logger = logging.getLogger(__name__)

_GRAMMARS = {"c": tree_sitter_c, "cpp": tree_sitter_cpp, "rust": tree_sitter_rust,
             "bash": tree_sitter_bash, "make": tree_sitter_make}

# Au-delà, on suppose un fichier généré (amalgamation, tables…) et on l'ignore
MAX_PARSE_BYTES = 8 * 1024 * 1024


@lru_cache(maxsize=None)
def get_parser(language: str) -> Parser:
    return Parser(Language(_GRAMMARS[language].language()))


def read_source(repo_root: Path, rel_path: str) -> bytes | None:
    """Contenu d'un fichier source, fins de ligne normalisées en LF.

    Git sous Windows convertit souvent les fins de ligne en CRLF au checkout.
    On normalise pour que le contenu analysé (et ses chaînes littérales) soit le
    même quel que soit l'OS. Les numéros de ligne sont inchangés."""
    try:
        data = (repo_root / rel_path).read_bytes()
    except OSError as exc:
        logger.warning("Fichier illisible (%s) : %s", type(exc).__name__, rel_path)
        return None
    if len(data) > MAX_PARSE_BYTES:
        logger.warning("Fichier trop gros, ignoré (%d octets) : %s", len(data), rel_path)
        return None
    return data.replace(b"\r\n", b"\n")


def parse_bytes(data: bytes, language: str) -> Node:
    return get_parser(language).parse(data).root_node


def parse_file(repo_root: Path, rel_path: str, language: str) -> Node | None:
    data = read_source(repo_root, rel_path)
    return None if data is None else parse_bytes(data, language)


def count_errors(root: Node) -> int:
    """Nombre de nœuds ERROR / MISSING de l'arbre."""
    if not root.has_error:
        return 0
    count, stack = 0, [root]
    while stack:
        node = stack.pop()
        if node.type == "ERROR" or node.is_missing:
            count += 1
        elif node.has_error:
            stack.extend(node.children)
    return count


def text(node: Node) -> str:
    return node.text.decode("utf-8", "replace")


def line(node: Node) -> int:
    return node.start_point[0] + 1


def end_line(node: Node) -> int:
    return node.end_point[0] + 1


def strip_generics(s: str) -> str:
    """ "Vec<T>::new" → "Vec::new" ; retire aussi les espaces.
    Les opérateurs C++ (`operator<`) sont laissés intacts."""
    if "operator" in s:
        return s.replace(" ", "")
    out, depth = [], 0
    for ch in s:
        if ch == "<":
            depth += 1
        elif ch == ">" and depth:
            depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out).replace(" ", "")


def path_segments(s: str) -> list[str]:
    """ "a::b<T>::f" → ["a", "b", "f"] """
    return [p for p in strip_generics(s).split("::") if p]


_ESCAPES = {"\\\\": "\\", '\\"': '"', "\\'": "'", "\\n": "\n", "\\t": "\t", "\\0": "\0"}
STRING_CONTENT = {"string_content", "escape_sequence", "raw_string_content"}


def string_value(node: Node) -> str | None:
    """Valeur d'une chaîne littérale C/C++/Rust (sans les guillemets)."""
    if node.type == "concatenated_string":  # "a" "b" en C
        parts = [string_value(c) for c in node.named_children
                 if c.type in ("string_literal", "raw_string_literal")]
        return None if any(p is None for p in parts) else "".join(parts)
    pieces = [c for c in node.named_children if c.type in STRING_CONTENT]
    if not pieces:
        return "" if node.type == "string_literal" else None
    return "".join(_ESCAPES.get(text(c), text(c)) if c.type == "escape_sequence"
                   else text(c) for c in pieces)


def walk(nodes: list[Node], skip: set[str], on_node: Callable[[Node], bool]) -> None:
    """Parcours en profondeur ; `on_node(n)` renvoie True pour descendre dans n.
    Les nœuds dont le type est dans `skip` (définitions imbriquées) sont ignorés."""
    stack = [n for n in reversed(nodes) if n.type not in skip]
    while stack:
        node = stack.pop()
        if on_node(node):
            stack.extend(c for c in reversed(node.named_children) if c.type not in skip)


# --------------------------------------------------------------------------- #
# Fonctions et résolution
# --------------------------------------------------------------------------- #

@dataclass
class Ctx:
    """Contexte d'un site d'appel, utilisé par les résolveurs."""
    file: str
    scope: tuple[str, ...] = ()       # portée englobante (namespace, classe, module…)
    class_qual: str | None = None     # classe / type de `this` / `self`
    mods: tuple[str, ...] = ()        # Rust : modules inline (`mod a { … }`)
    fn_qual: str | None = None        # qualname de la fonction appelante


@dataclass
class TSFunction:
    node: FunctionNode
    ctx: Ctx
    calls: list[RawCall] = field(default_factory=list)
    strings: list[StrLit] = field(default_factory=list)


def add_or_merge(table: dict[str, TSFunction], fn: TSFunction) -> TSFunction:
    """Deux définitions de même qualname dans un fichier (surcharges C++,
    `#[cfg]` alternatifs ou impl de plusieurs traits en Rust) → un seul nœud."""
    old = table.get(fn.node.qualname)
    if old is None:
        table[fn.node.qualname] = fn
        return fn
    old.node.n_overloads += 1
    old.node.lineno = min(old.node.lineno, fn.node.lineno)
    old.node.end_lineno = max(old.node.end_lineno, fn.node.end_lineno)
    old.calls.extend(fn.calls)
    old.strings.extend(fn.strings)
    return old


def pick(candidates: list[TSFunction] | None, file: str) -> TSFunction | None:
    """Un seul candidat → lui ; plusieurs → celui du même fichier s'il est unique."""
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    same_file = [c for c in candidates if c.node.file == file]
    return same_file[0] if len(same_file) == 1 else None

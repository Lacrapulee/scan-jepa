"""Extraction C / C++ via tree-sitter : fonctions, appels, #include, chaînes.

Différence majeure avec Python : en C, `#include` COPIE le texte d'un en-tête dans
le fichier ; il ne dit pas d'où vient chaque nom. Tous les noms non `static`
finissent dans un espace global unique, que l'éditeur de liens (linker) recolle.
La résolution des appels se fait donc par nom, à deux niveaux de confiance :
  - "scope"       : même fichier, même classe (`this->m()`, appel implicite),
                    même namespace, ou chemin explicite `ns::f()` ;
  - "unique_name" : nom global défini dans un AUTRE fichier, et un seul fichier
                    du dépôt le définit.
Une fonction `static` (ou dans un namespace anonyme) n'est visible que dans son
fichier : elle ne peut jamais être la cible d'un appel venu d'ailleurs.

Limites : appels via pointeur de fonction (`(*fp)()`, tables de callbacks, IFUNC
— le mécanisme de la backdoor xz !), fonctions générées par macro, méthodes
appelées sur un objet (`obj.m()` : il faudrait connaître le type de `obj`).
Toutes les branches `#ifdef` sont analysées, sans savoir laquelle est compilée.
"""

from __future__ import annotations

import posixpath
import re
from collections import defaultdict
from pathlib import Path

from tree_sitter import Node

from .model import FunctionNode, LangExtraction, RawCall, StrLit
from .references import PathIndex
from .treesitter_common import (
    Ctx, TSFunction, add_or_merge, count_errors, end_line, line, parse_bytes,
    path_segments, pick, read_source, string_value, text, walk,
)

EXTENSIONS = {
    ".c": "c",
    ".h": "cpp", ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".c++": "cpp",
    ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp", ".inl": "cpp", ".ipp": "cpp",
    ".tpp": "cpp",
}

C_STD_HEADERS = {
    "assert.h", "complex.h", "ctype.h", "errno.h", "fenv.h", "float.h", "inttypes.h",
    "iso646.h", "limits.h", "locale.h", "math.h", "setjmp.h", "signal.h",
    "stdalign.h", "stdarg.h", "stdatomic.h", "stdbool.h", "stddef.h", "stdint.h",
    "stdio.h", "stdlib.h", "stdnoreturn.h", "string.h", "tgmath.h", "threads.h",
    "time.h", "uchar.h", "wchar.h", "wctype.h",
}

CLASS_TYPES = {"class_specifier", "struct_specifier", "union_specifier"}
# Nœuds qui peuvent contenir des définitions : on y descend récursivement
CONTAINER_TYPES = {
    "declaration_list", "field_declaration_list", "linkage_specification",
    "template_declaration", "declaration", "field_declaration", "type_definition",
    "preproc_if", "preproc_ifdef", "preproc_else", "preproc_elif", "preproc_elifdef",
}
# Dans un corps de fonction, on ne descend pas dans ces définitions imbriquées
SKIP_IN_BODY = {"function_definition"} | CLASS_TYPES
STRING_TYPES = {"string_literal", "raw_string_literal", "concatenated_string"}
# Déclarateurs qui enveloppent le function_declarator : `int *f()`, `T& f()`…
WRAPPER_DECLARATORS = {
    "pointer_declarator", "reference_declarator", "parenthesized_declarator",
    "attributed_declarator",
}


def _function_name(decl: Node | None) -> Node | None:
    """Nœud du nom dans un déclarateur de fonction, en traversant les enveloppes.

    `int f(int)`                 → f
    `T& Foo::get()`              → Foo::get
    `int (*resolver(void))(void)` → resolver   (fonction qui RENVOIE un pointeur
                                    de fonction : deux function_declarator imbriqués,
                                    forme typique d'un résolveur IFUNC)
    """
    seen_function = False
    while decl is not None and (decl.type in WRAPPER_DECLARATORS
                                or decl.type == "function_declarator"):
        seen_function |= decl.type == "function_declarator"
        inner = decl.child_by_field_name("declarator")
        if inner is None and decl.named_children:  # parenthesized_declarator
            inner = decl.named_children[0]
        decl = inner
    return decl if seen_function else None


def _classify_call(call: Node) -> RawCall:
    func = call.child_by_field_name("function")
    if func is None:
        return RawCall("dynamic", "")
    if func.type == "template_function":  # f<int>(…)
        name = func.child_by_field_name("name")
        func = name if name is not None else func
    if func.type == "identifier":
        return RawCall("name", text(func))
    if func.type == "qualified_identifier":
        return RawCall("path", ".".join(path_segments(text(func))))
    if func.type == "field_expression":
        arg = func.child_by_field_name("argument")
        field = func.child_by_field_name("field")
        name = text(field) if field is not None else ""
        if arg is not None and arg.type == "this":
            return RawCall("self", name)
        return RawCall("method", name)
    return RawCall("dynamic", text(func)[:80])


class _FileVisitor:
    def __init__(self, rel: str, language: str):
        self.rel = rel
        self.language = language
        self.functions: dict[str, TSFunction] = {}
        self.file_calls: list[RawCall] = []
        self.file_strings: list[StrLit] = []
        self.includes: list[tuple[str, str, int]] = []  # (local|system, nom, ligne)

    # --- collecte des appels et chaînes d'un sous-arbre ---------------------
    def _scan(self, nodes: list[Node], calls: list[RawCall], strings: list[StrLit]) -> None:
        def on_node(n: Node) -> bool:
            if n.type == "call_expression":
                calls.append(_classify_call(n))
            elif n.type in STRING_TYPES:
                value = string_value(n)
                if value is not None:
                    strings.append(StrLit(value, line(n)))
                return False
            elif n.type == "preproc_include":
                self._add_include(n)
                return False
            return True
        walk(nodes, SKIP_IN_BODY, on_node)

    def _add_include(self, node: Node) -> None:
        path = node.child_by_field_name("path")
        if path is None:
            return
        if path.type == "system_lib_string":
            self.includes.append(("system", text(path).strip("<>"), line(node)))
        elif path.type == "string_literal":
            value = string_value(path)
            if value:
                self.includes.append(("local", value, line(node)))

    # --- parcours des définitions --------------------------------------------
    def visit(self, node: Node, scope: list[str], in_class: str | None,
              local: bool) -> None:
        for child in node.named_children:
            t = child.type
            if t == "function_definition":
                self._add_function(child, scope, in_class, local)
            elif t == "namespace_definition":
                name = child.child_by_field_name("name")
                body = child.child_by_field_name("body")
                if body is None:
                    continue
                if name is None:  # namespace anonyme : contenu local au fichier
                    self.visit(body, scope, None, True)
                else:
                    self.visit(body, scope + path_segments(text(name)), None, local)
            elif t in CLASS_TYPES:
                name = child.child_by_field_name("name")
                body = child.child_by_field_name("body")
                if name is not None and body is not None:
                    cls = scope + path_segments(text(name))
                    self.visit(body, cls, ".".join(cls), local)
            elif t == "preproc_include":
                self._add_include(child)
            elif t in CONTAINER_TYPES:
                self.visit(child, scope, in_class, local)
            else:
                # Code hors fonction : initialiseurs globaux, attributs de classe…
                self._scan([child], self.file_calls, self.file_strings)

    def _add_function(self, node: Node, scope: list[str], in_class: str | None,
                      local: bool) -> None:
        name_node = _function_name(node.child_by_field_name("declarator"))
        if name_node is None:
            return  # définition masquée par une macro, illisible statiquement
        parts = path_segments(text(name_node))  # "Foo::bar" → ["Foo", "bar"]
        if not parts:
            return
        qual_parts = scope + parts
        # `void Foo::bar()` défini hors de la classe : Foo est la classe de `this`
        if in_class is not None:
            class_qual = in_class
        elif len(parts) > 1:
            class_qual = ".".join(scope + parts[:-1])
        else:
            class_qual = None
        is_static = any(c.type == "storage_class_specifier" and text(c) == "static"
                        for c in node.children)
        # `static` hors classe = visible seulement dans ce fichier
        is_local = local or (is_static and in_class is None and len(parts) == 1)

        fn = TSFunction(
            node=FunctionNode(
                file=self.rel,
                qualname=".".join(qual_parts),
                language=self.language,
                lineno=line(node),
                end_lineno=end_line(node),
                is_method=class_qual is not None,
                is_local=is_local,
            ),
            ctx=Ctx(file=self.rel, scope=tuple(qual_parts[:-1]), class_qual=class_qual),
        )
        body = node.child_by_field_name("body")
        if body is not None:
            self._scan(body.named_children, fn.calls, fn.strings)
        add_or_merge(self.functions, fn)


class _Resolver:
    def __init__(self, functions: list[TSFunction]):
        self.by_qual: dict[str, list[TSFunction]] = defaultdict(list)
        self.by_last: dict[str, list[TSFunction]] = defaultdict(list)
        for f in functions:
            self.by_qual[f.node.qualname].append(f)
            self.by_last[f.node.qualname.rsplit(".", 1)[-1]].append(f)

    @staticmethod
    def _visible(cands: list[TSFunction], file: str) -> list[TSFunction]:
        return [c for c in cands if not c.node.is_local or c.node.file == file]

    def resolve(self, ctx: Ctx, call: RawCall) -> tuple[str, str] | None:
        if call.kind == "self":
            if ctx.class_qual:
                f = pick(self._visible(self.by_qual.get(f"{ctx.class_qual}.{call.target}", []),
                                       ctx.file), ctx.file)
                if f:
                    return f.node.id, "scope"
            return None
        if call.kind not in ("name", "path"):
            return None
        # 1) Portées englobantes, de la plus proche à la plus large :
        #    dans ns::Foo::bar, `baz()` peut viser ns.Foo.baz, ns.baz puis baz.
        for i in range(len(ctx.scope), -1, -1):
            q = ".".join(ctx.scope[:i] + (call.target,))
            f = pick(self._visible(self.by_qual.get(q, []), ctx.file), ctx.file)
            if f:
                explicit = i > 0 or "." in call.target or f.node.file == ctx.file
                return f.node.id, "scope" if explicit else "unique_name"
        # 2) Repli : un seul symbole du dépôt se termine par ce nom
        #    (ex. fonction d'un namespace importé par `using namespace`)
        last = call.target.rsplit(".", 1)[-1]
        cands = [c for c in self._visible(self.by_last.get(last, []), ctx.file)
                 if c.node.qualname == call.target
                 or c.node.qualname.endswith("." + call.target)]
        if len(cands) == 1:
            return cands[0].node.id, "unique_name"
        return None


# --------------------------------------------------------------------------- #
# Macros : émulation PRUDENTE du préprocesseur
# --------------------------------------------------------------------------- #
#
# tree-sitter n'exécute pas le préprocesseur C. Or beaucoup de projets annotent
# leurs fonctions avec des macros :
#     int ZEXPORT deflate(z_streamp strm)   // ZEXPORT = "" ou WINAPI
#     local int helper(void)                // #define local static
# Sans préprocesseur, ces mots inconnus cassent l'analyse (nœuds ERROR).
# On applique donc deux corrections, en préservant les numéros de ligne :
#   1. une macro définie comme un mot-clé (`#define local static`) est remplacée
#      par ce mot-clé — exactement ce que ferait le préprocesseur ;
#   2. une macro « d'annotation » qui apparaît dans une erreur d'analyse est
#      effacée, et on ne garde le résultat que s'il a MOINS d'erreurs.
# Les lignes de préprocesseur (#define, #ifdef…) ne sont jamais modifiées.

KEYWORD_VALUES = {"static", "extern", "inline", "const", "volatile", "register",
                  "__inline", "__inline__", "__forceinline"}
_DEFINE = re.compile(rb"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)(?![\w(])[ \t]*(.*)$", re.M)
_ALL_CAPS = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_VALUE_TOKENS = re.compile(r"__declspec\s*\([^)]*\)|__attribute__\s*\(\(.*?\)\)|\S+")
# Qualificatifs de pointeur des compilateurs 16 bits (FAR → far / _far)
POINTER_QUALIFIERS = {"far", "_far", "__far", "near", "_near", "__near", "huge", "_huge"}


def _is_annotation_value(value: str) -> bool:
    """Valeur de macro qui n'est qu'une annotation : vide, convention d'appel en
    MAJUSCULES (WINAPI), __declspec(…), __attribute__((…)), __cdecl, far…
    `z_uLong` (un type) ou `unsigned long` ne sont PAS des annotations."""
    for tok in _VALUE_TOKENS.findall(value):
        if not (tok.startswith(("__declspec", "__attribute__", "__"))
                or _ALL_CAPS.match(tok) or tok in POINTER_QUALIFIERS):
            return False
    return True
_WORD = re.compile(r"[A-Za-z_]\w*")
MAX_ERROR_TEXT = 60   # on n'exploite que les petites erreurs (un ou deux mots)


def _collect_macros(sources: dict[str, bytes]) -> dict[str, set[str]]:
    """`#define NOM valeur` simples (pas les macros-fonctions) → valeurs vues."""
    macros: dict[str, set[str]] = defaultdict(set)
    for data in sources.values():
        for name, value in _DEFINE.findall(data):
            value = value.split(b"/*")[0].split(b"//")[0].strip()
            macros[name.decode()].add(value.decode("utf-8", "replace"))
    return macros


def _rewrite(data: bytes, replacements: dict[str, str]) -> bytes:
    """Remplace des mots entiers hors des lignes de préprocesseur.
    Valeur "" → le mot est effacé (espaces de même longueur)."""
    if not replacements:
        return data
    pattern = re.compile(rb"\b(" + b"|".join(
        re.escape(k.encode()) for k in sorted(replacements, key=len, reverse=True)
    ) + rb")\b")

    def sub(m: re.Match) -> bytes:
        word = m.group(1)
        return replacements[word.decode()].encode() or b" " * len(word)

    out, in_directive = [], False
    for ln in data.split(b"\n"):
        if in_directive or ln.lstrip().startswith(b"#"):
            out.append(ln)
            in_directive = ln.rstrip().endswith(b"\\")  # #define sur plusieurs lignes
        else:
            out.append(pattern.sub(sub, ln))
    return b"\n".join(out)


def _count_functions(root: Node) -> int:
    count, stack = 0, [root]
    while stack:
        node = stack.pop()
        if node.type == "function_definition":
            count += 1
        stack.extend(node.named_children)
    return count


def _error_words(root: Node) -> set[str]:
    words, stack = set(), [root]
    while stack:
        node = stack.pop()
        if node.type == "ERROR":
            if node.end_byte - node.start_byte <= MAX_ERROR_TEXT:
                words.update(_WORD.findall(text(node)))
        elif node.has_error:
            stack.extend(node.children)
    return words


class _MacroFixer:
    def __init__(self, macros: dict[str, set[str]]):
        self.macros = macros
        # 1) Macros-mots-clés : leurs définitions non vides donnent toutes le même
        #    mot-clé (`#define local static`, parfois `#define local` sur un
        #    compilateur exotique : on retient `static`)
        self.keywords = {}
        for name, vals in macros.items():
            non_empty = vals - {""}
            if len(non_empty) == 1 and next(iter(non_empty)) in KEYWORD_VALUES:
                self.keywords[name] = next(iter(non_empty))

    def is_annotation(self, word: str) -> bool:
        """Mot effaçable : macro du dépôt dont TOUTES les définitions sont des
        annotations, ou mot EN_MAJUSCULES défini hors du dépôt (WINAPI…)."""
        if word in self.macros:
            return all(_is_annotation_value(v) for v in self.macros[word])
        return bool(_ALL_CAPS.match(word))

    def parse(self, data: bytes, language: str) -> Node:
        data = _rewrite(data, self.keywords)
        root = parse_bytes(data, language)
        erased: dict[str, str] = {}
        for _ in range(2):  # deux passes au plus : une erreur peut en masquer une autre
            if not root.has_error:
                break
            words = {w for w in _error_words(root)
                     if w not in erased and self.is_annotation(w)}
            if not words:
                break
            candidate = dict(erased, **{w: "" for w in words})
            new_root = parse_bytes(_rewrite(data, candidate), language)
            # Garde-fous : moins d'erreurs ET aucune définition de fonction perdue
            if (count_errors(new_root) >= count_errors(root)
                    or _count_functions(new_root) < _count_functions(root)):
                break  # l'effacement n'aide pas : on garde l'analyse précédente
            root, erased = new_root, candidate
        return root


def _resolve_include(ext: LangExtraction, kind: str, name: str, file: str,
                     index: PathIndex) -> str | None:
    if kind == "local":
        # Règle du compilateur : d'abord relatif au fichier qui inclut
        rel = posixpath.normpath(posixpath.join(posixpath.dirname(file), name))
        if not rel.startswith("../") and rel in index.paths:
            return rel
        found = index.resolve(name, file)
        return found[0] if found else None
    # <…> : bibliothèque standard, en-tête fourni par le dépôt, ou dépendance
    is_std = name in C_STD_HEADERS or ("." not in name and "/" not in name)
    if not is_std:
        found = index.resolve(name, file)
        if found:
            return found[0]
    return ext.add_dependency("c", name, is_std)


def extract_cpp(repo_root: str | Path, repo_paths: list[str]) -> LangExtraction:
    repo_root = Path(repo_root).resolve()
    ext = LangExtraction("c/cpp")
    index = PathIndex(repo_paths)
    sources: dict[str, bytes] = {}
    for rel in repo_paths:
        if posixpath.splitext(rel)[1].lower() in EXTENSIONS:
            data = read_source(repo_root, rel)
            if data is not None:
                sources[rel] = data
    fixer = _MacroFixer(_collect_macros(sources))

    visitors: list[_FileVisitor] = []
    for rel, data in sources.items():
        language = EXTENSIONS[posixpath.splitext(rel)[1].lower()]
        root = fixer.parse(data, language)
        ext.parse_errors[rel] = root.has_error
        visitor = _FileVisitor(rel, language)
        visitor.visit(root, [], None, False)
        visitors.append(visitor)

    functions = [f for v in visitors for f in v.functions.values()]
    resolver = _Resolver(functions)
    for fn in functions:
        fn.node.n_calls = len(fn.calls)
        ext.functions.append(fn.node)
        ext.record_calls(fn.node.id, [resolver.resolve(fn.ctx, c) for c in fn.calls])
        ext.strings.extend((fn.node.id, fn.node.file, s) for s in fn.strings)
    for v in visitors:
        file_ctx = Ctx(file=v.rel)
        ext.record_calls(v.rel, [resolver.resolve(file_ctx, c) for c in v.file_calls])
        ext.strings.extend((v.rel, v.rel, s) for s in v.file_strings)
        for kind, name, lineno in v.includes:
            target = _resolve_include(ext, kind, name, v.rel, index)
            if target is None:
                ext.unresolved_imports += 1   # en-tête généré (config.h…) ou absent
            else:
                ext.add_import(v.rel, target, lineno)
    return ext

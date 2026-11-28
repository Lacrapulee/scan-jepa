"""Extraction des fonctions, appels, imports et chaînes d'un dépôt Python, via `ast`.

Analogie vision : `ast.parse` fait pour le code ce qu'une segmentation hiérarchique
fait pour une image. Le texte brut (les « pixels ») devient un arbre d'objets
emboîtés : module → classe → fonction → instruction. On récupère ici les régions
« fonction » et, pour chacune, la liste des appels et des chaînes qu'elle contient.

La résolution des appels est statique et « au mieux » :
  1. `f()`          → fonction `f` du même fichier (ou fonction imbriquée locale) ;
  2. `self.m()`     → méthode `m` de la classe englobante ;
  3. `x.f()`, `f()` → fonction d'un autre fichier, retrouvée via les imports.
Tout le reste (bibliothèques externes, appels sur des objets dont on ignore le type,
appels dynamiques) est seulement compté comme « non résolu ».

Le code exécuté au niveau du module (hors fonctions) est attribué au fichier :
ses appels deviennent des arêtes `File → Function`.
"""

from __future__ import annotations

import ast
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .files import iter_repo_files
from .model import FunctionNode, LangExtraction, RawCall, StrLit
from .model import dependency_id as _dependency_id

logger = logging.getLogger(__name__)

# Fonctions qui assemblent des chemins : `os.path.join("a", "b")` → "a/b"
PATH_JOIN_FUNCS = {
    "os.path.join", "path.join", "posixpath.join", "join",
    "Path", "pathlib.Path", "PurePath", "PurePosixPath", "pathlib.PurePath",
}

STDLIB_MODULES = sys.stdlib_module_names


# --------------------------------------------------------------------------- #
# Structures de données
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ImportRecord:
    target: str        # module visé, ex. "pkg.core" ou "pkg.core.helper"
    lineno: int
    is_relative: bool  # `from .x import y` : forcément interne au dépôt


@dataclass
class FunctionInfo:
    file: str                 # chemin relatif au dépôt, séparateurs « / »
    qualname: str             # ex. "Engine.run.step"
    lineno: int
    end_lineno: int
    is_async: bool
    is_method: bool
    class_qualname: str | None    # classe dont `self` est l'instance (si connue)
    calls: list[RawCall] = field(default_factory=list)
    strings: list[StrLit] = field(default_factory=list)

    @property
    def id(self) -> str:
        """ID stable du nœud : `chemin/du/fichier::NomQualifié`."""
        return f"{self.file}::{self.qualname}"


@dataclass
class ModuleInfo:
    file: str                         # chemin relatif, ex. "pkg/core.py"
    names: list[str]                  # noms de module possibles, ex. ["pkg.core"]
    is_package: bool                  # True pour un __init__.py
    imports: dict[str, str] = field(default_factory=dict)  # nom local → cible pointée
    import_records: list[ImportRecord] = field(default_factory=list)
    functions: dict[str, FunctionInfo] = field(default_factory=dict)  # qualname → info
    classes: set[str] = field(default_factory=set)         # qualnames des classes
    module_calls: list[RawCall] = field(default_factory=list)    # code hors fonctions
    module_strings: list[StrLit] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Parcours d'un fichier
# --------------------------------------------------------------------------- #

def module_names_for(rel_path: str) -> tuple[list[str], bool]:
    """Nom(s) de module Python correspondant à un chemin de fichier.

    "pkg/core.py" → ["pkg.core"] ; "pkg/__init__.py" → ["pkg"].
    Pour une disposition `src/`, on enregistre aussi le nom sans le préfixe `src.`.
    """
    parts = rel_path[:-3].split("/")  # retire ".py"
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    names = [".".join(parts)] if parts else []
    if len(parts) > 1 and parts[0] == "src":
        names.append(".".join(parts[1:]))
    return names, is_package


def _dotted_name(node: ast.expr) -> str | None:
    """`a.b.c` (chaîne d'attributs sur un simple nom) → "a.b.c", sinon None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _classify_call(call: ast.Call, self_name: str | None) -> RawCall:
    dotted = _dotted_name(call.func)
    if dotted is None:
        return RawCall("dynamic", ast.unparse(call.func))
    if "." not in dotted:
        return RawCall("name", dotted)
    root, rest = dotted.split(".", 1)
    if self_name is not None and root == self_name and "." not in rest:
        return RawCall("self", rest)
    return RawCall("attr", dotted)


def fold_path(node: ast.AST) -> str | None:
    """Valeur d'une expression de chemin construite uniquement à partir de littéraux.

    "a/b"                        → "a/b"
    os.path.join("a", "b")       → "a/b"
    Path("a") / "b"              → "a/b"
    "a/" + "b"                   → "a/b"
    Tout ce qui dépend d'une variable → None.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if (isinstance(node, ast.Call) and node.args and not node.keywords
            and _dotted_name(node.func) in PATH_JOIN_FUNCS):
        parts = [fold_path(a) for a in node.args]
        if all(p is not None for p in parts):
            return "/".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Add)):
        left, right = fold_path(node.left), fold_path(node.right)
        if left is not None and right is not None:
            return f"{left}/{right}" if isinstance(node.op, ast.Div) else left + right
    return None


def _scan_scope(nodes: list[ast.stmt], skip: tuple[type, ...],
                self_name: str | None) -> tuple[list[RawCall], list[StrLit]]:
    """Appels et chaînes d'une portée, sans descendre dans les nœuds de type `skip`
    (les définitions imbriquées forment leurs propres nœuds du graphe).

    Une expression de chemin recollée (`os.path.join("a", "b")`) est enregistrée
    en entier ; ses morceaux ("a", "b") ne sont pas enregistrés séparément.
    """
    calls: list[RawCall] = []
    strings: list[StrLit] = []
    # Pile de (nœud, est-on à l'intérieur d'un chemin déjà recollé ?)
    stack: list[tuple[ast.AST, bool]] = [
        (n, False) for n in reversed(nodes) if not isinstance(n, skip)]
    while stack:
        node, in_folded = stack.pop()
        if isinstance(node, ast.Call):
            calls.append(_classify_call(node, self_name))
        if not in_folded:
            folded = fold_path(node)
            if folded is not None:
                strings.append(StrLit(folded, getattr(node, "lineno", 0)))
                in_folded = True
        for child in reversed(list(ast.iter_child_nodes(node))):
            if not isinstance(child, skip):
                stack.append((child, in_folded))
    return calls, strings


NESTED_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


class _DefinitionVisitor:
    """Parcourt l'arbre et enregistre fonctions et classes d'un module."""

    def __init__(self, module: ModuleInfo):
        self.module = module

    def visit_body(self, body: list[ast.stmt], scope: list[str],
                   in_class: str | None, self_ctx: tuple[str, str] | None) -> None:
        """
        scope    : noms englobants (pour construire le qualname)
        in_class : qualname de la classe si on est directement dans son corps
        self_ctx : (nom du paramètre self, qualname de la classe) hérité des
                   méthodes englobantes — permet de résoudre `self.m()` dans une
                   fonction imbriquée (fermeture sur `self`).
        """
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._visit_function(stmt, scope, in_class, self_ctx)
            elif isinstance(stmt, ast.ClassDef):
                qual = ".".join(scope + [stmt.name])
                self.module.classes.add(qual)
                self.visit_body(stmt.body, scope + [stmt.name], qual, self_ctx)
            else:
                # Les blocs if/try/with/for au niveau module ou classe peuvent
                # contenir des définitions (ex. `if sys.platform == ...: def f()`)
                for sub_body in _sub_bodies(stmt):
                    self.visit_body(sub_body, scope, in_class, self_ctx)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef,
                        scope: list[str], in_class: str | None,
                        self_ctx: tuple[str, str] | None) -> None:
        qualname = ".".join(scope + [node.name])
        is_method = in_class is not None
        if is_method:
            args = node.args.posonlyargs + node.args.args
            is_static = any(_dotted_name(d) == "staticmethod" for d in node.decorator_list)
            if args and not is_static:
                self_ctx = (args[0].arg, in_class)

        info = FunctionInfo(
            file=self.module.file,
            qualname=qualname,
            lineno=node.lineno,
            end_lineno=node.end_lineno or node.lineno,
            is_async=isinstance(node, ast.AsyncFunctionDef),
            is_method=is_method,
            class_qualname=self_ctx[1] if self_ctx else None,
        )
        self_name = self_ctx[0] if self_ctx else None
        info.calls, info.strings = _scan_scope(node.body, NESTED_DEFS, self_name)
        # En cas de redéfinition (même qualname), la dernière définition gagne,
        # comme à l'exécution.
        self.module.functions[qualname] = info

        # Fonctions et classes imbriquées
        self.visit_body(node.body, scope + [node.name], None, self_ctx)


def _sub_bodies(stmt: ast.stmt) -> list[list[ast.stmt]]:
    """Corps imbriqués d'une instruction composée (hors fonctions/classes)."""
    bodies: list[list[ast.stmt]] = []
    for attr in ("body", "orelse", "finalbody"):
        value = getattr(stmt, attr, None)
        if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
            bodies.append(value)
    for handler in getattr(stmt, "handlers", []) or []:
        bodies.append(handler.body)
    for case in getattr(stmt, "cases", []) or []:  # match/case
        bodies.append(case.body)
    return bodies


def _package_of(module: ModuleInfo) -> str:
    name = module.names[0] if module.names else ""
    if module.is_package:
        return name
    return name.rpartition(".")[0]


def _collect_imports(tree: ast.Module, module: ModuleInfo) -> None:
    """Table « nom local → cible » et liste des imports du fichier.

    `import a.b`           → {"a": "a"}           (seul `a` est lié localement)
    `import a.b as z`      → {"z": "a.b"}
    `from a.b import f`    → {"f": "a.b.f"}
    `from .core import f`  → résolu par rapport au paquet courant
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                module.import_records.append(ImportRecord(alias.name, node.lineno, False))
                if alias.asname:
                    module.imports[alias.asname] = alias.name
                else:
                    root = alias.name.split(".")[0]
                    module.imports[root] = root
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:  # import relatif
                package = _package_of(module)
                pkg_parts = package.split(".") if package else []
                up = node.level - 1
                if up > len(pkg_parts):
                    continue  # import relatif qui sort du dépôt
                pkg_parts = pkg_parts[: len(pkg_parts) - up]
                base = ".".join(pkg_parts + ([base] if base else []))
            for alias in node.names:
                if alias.name == "*":
                    if base:
                        module.import_records.append(
                            ImportRecord(base, node.lineno, bool(node.level)))
                    continue
                full = f"{base}.{alias.name}" if base else alias.name
                module.import_records.append(ImportRecord(full, node.lineno, bool(node.level)))
                module.imports[alias.asname or alias.name] = full


def parse_file(repo_root: Path, path: Path) -> ModuleInfo | None:
    """Analyse un fichier .py. Renvoie None (avec avertissement) s'il est illisible."""
    rel_path = path.relative_to(repo_root).as_posix()
    try:
        source = path.read_bytes()
        # ast.parse accepte des bytes et respecte la déclaration d'encodage du fichier
        tree = ast.parse(source, filename=rel_path)
    except (SyntaxError, ValueError, UnicodeDecodeError) as exc:
        logger.warning("Fichier ignoré (%s) : %s", type(exc).__name__, rel_path)
        return None

    names, is_package = module_names_for(rel_path)
    module = ModuleInfo(file=rel_path, names=names, is_package=is_package)
    _collect_imports(tree, module)
    _DefinitionVisitor(module).visit_body(tree.body, [], None, None)
    # Code au niveau module : on descend dans les corps de classe (attributs de
    # classe), mais pas dans les fonctions.
    module.module_calls, module.module_strings = _scan_scope(
        tree.body, (ast.FunctionDef, ast.AsyncFunctionDef), None)
    return module


# --------------------------------------------------------------------------- #
# Résolution des appels et des imports
# --------------------------------------------------------------------------- #

class CallResolver:
    """Transforme des RawCall en IDs de fonctions du dépôt (ou None)."""

    MAX_DEPTH = 5  # garde-fou contre les ré-exports circulaires

    def __init__(self, modules: list[ModuleInfo]):
        self.modules = modules
        self.by_name: dict[str, ModuleInfo] = {}
        for m in modules:
            for n in m.names:
                self.by_name.setdefault(n, m)

    def resolve(self, module: ModuleInfo, call: RawCall,
                scope: str | None = None, class_qualname: str | None = None) -> str | None:
        """scope : qualname de la fonction appelante (None = niveau module)."""
        if call.kind == "name":
            return self._resolve_local_name(module, scope, call.target)
        if call.kind == "self":
            if class_qualname:
                return self._lookup(module, f"{class_qualname}.{call.target}")
            return None
        if call.kind == "attr":
            root, rest = call.target.split(".", 1)
            # Méthode appelée sur une classe du même fichier : `Classe.m()`
            if root in module.classes:
                return self._lookup(module, call.target)
            if root in module.imports:
                return self.resolve_dotted(f"{module.imports[root]}.{rest}")
            return None
        return None  # "dynamic"

    def resolve_in_function(self, module: ModuleInfo, func: FunctionInfo,
                            call: RawCall) -> str | None:
        return self.resolve(module, call, func.qualname, func.class_qualname)

    def _resolve_local_name(self, module: ModuleInfo, scope: str | None,
                            name: str) -> str | None:
        # 1) Fonction imbriquée visible depuis la portée courante :
        #    dans `a.b`, `f()` peut viser `a.b.f`, puis `a.f`.
        #    (on ne remonte pas dans les portées de classe : Python ne le fait pas)
        if scope:
            parts = scope.split(".")
            for i in range(len(parts), 0, -1):
                prefix = ".".join(parts[:i])
                if prefix in module.classes:
                    continue
                found = self._lookup(module, f"{prefix}.{name}")
                if found:
                    return found
        # 2) Définition au niveau module
        found = self._lookup(module, name)
        if found:
            return found
        # 3) Nom importé
        if name in module.imports:
            return self.resolve_dotted(module.imports[name])
        return None

    def _lookup(self, module: ModuleInfo, qualname: str) -> str | None:
        """Fonction `qualname` du module ; une classe renvoie vers son __init__."""
        if qualname in module.functions:
            return module.functions[qualname].id
        if qualname in module.classes and f"{qualname}.__init__" in module.functions:
            return module.functions[f"{qualname}.__init__"].id
        return None

    def resolve_dotted(self, dotted: str, depth: int = 0) -> str | None:
        """ "pkg.core.helper" → ID de la fonction, en cherchant le plus long
        préfixe qui est un module du dépôt."""
        if depth > self.MAX_DEPTH:
            return None
        parts = dotted.split(".")
        for i in range(len(parts) - 1, 0, -1):
            module = self.by_name.get(".".join(parts[:i]))
            if module is None:
                continue
            rest = parts[i:]
            found = self._lookup(module, ".".join(rest))
            if found:
                return found
            # Ré-export : `pkg/__init__.py` fait `from .core import helper`
            if rest[0] in module.imports:
                target = ".".join([module.imports[rest[0]]] + rest[1:])
                return self.resolve_dotted(target, depth + 1)
            return None
        return None

    def resolve_import(self, record: ImportRecord) -> str | None:
        """Import → chemin du fichier du dépôt, ou `dep::nom` si externe.

        `from pkg.core import helper` donne la cible "pkg.core.helper" : on prend le
        plus long préfixe qui est un module du dépôt ("pkg.core" → pkg/core.py).
        """
        parts = record.target.split(".")
        for i in range(len(parts), 0, -1):
            module = self.by_name.get(".".join(parts[:i]))
            if module is not None:
                return module.file
        if record.is_relative or not parts[0]:
            return None  # interne mais introuvable : on ne l'invente pas
        return dependency_id(parts[0])


def dependency_id(name: str) -> str:
    return _dependency_id("py", name)


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #

@dataclass
class ExtractionResult:
    modules: list[ModuleInfo]
    skipped_files: list[str]
    # (appelant, appelé) → nombre de sites d'appel. L'appelant est une fonction,
    # ou un fichier pour le code exécuté au niveau module.
    edges: dict[tuple[str, str], int]
    # ID de fonction ou chemin de fichier → nombre d'appels non résolus
    unresolved: dict[str, int]
    # (fichier, cible) → (nombre d'imports, première ligne). Cible = fichier ou dep::x
    imports: dict[tuple[str, str], tuple[int, int]]
    unresolved_imports: int

    @property
    def functions(self) -> list[FunctionInfo]:
        return [f for m in self.modules for f in m.functions.values()]

    def to_extraction(self) -> LangExtraction:
        """Conversion vers le format commun à tous les langages."""
        ext = LangExtraction("python")
        for m in self.modules:
            ext.parse_errors[m.file] = False
        for f in self.skipped_files:
            ext.parse_errors[f] = True
        for func in self.functions:
            ext.functions.append(FunctionNode(
                file=func.file, qualname=func.qualname, language="python",
                lineno=func.lineno, end_lineno=func.end_lineno,
                is_method=func.is_method, is_async=func.is_async,
                n_calls=len(func.calls)))
            ext.strings.extend((func.id, func.file, s) for s in func.strings)
        for m in self.modules:
            ext.strings.extend((m.file, m.file, s) for s in m.module_strings)
        for (src, dst), count in self.edges.items():
            for _ in range(count):
                ext.add_call(src, dst, "scope")  # Python : résolution par portée/imports
        ext.unresolved = dict(self.unresolved)
        ext.n_call_sites = (sum(len(f.calls) for f in self.functions)
                            + sum(len(m.module_calls) for m in self.modules))
        ext.imports = dict(self.imports)
        ext.unresolved_imports = self.unresolved_imports
        prefix = _dependency_id("py", "")
        for _, target in self.imports:
            if target.startswith(prefix):
                name = target[len(prefix):]
                ext.add_dependency("py", name, name in STDLIB_MODULES)
        return ext


def extract_repo(repo_root: str | Path) -> ExtractionResult:
    repo_root = Path(repo_root).resolve()
    modules: list[ModuleInfo] = []
    skipped: list[str] = []
    for path in iter_repo_files(repo_root):
        if path.suffix != ".py":
            continue
        module = parse_file(repo_root, path)
        if module is None:
            skipped.append(path.relative_to(repo_root).as_posix())
        else:
            modules.append(module)

    resolver = CallResolver(modules)
    edges: dict[tuple[str, str], int] = {}
    unresolved: dict[str, int] = {}

    def add_calls(source_id: str, targets: list[str | None]) -> None:
        unresolved[source_id] = sum(t is None for t in targets)
        for t in targets:
            if t is not None:
                edges[(source_id, t)] = edges.get((source_id, t), 0) + 1

    imports: dict[tuple[str, str], tuple[int, int]] = {}
    unresolved_imports = 0
    for module in modules:
        for func in module.functions.values():
            add_calls(func.id, [resolver.resolve_in_function(module, func, c)
                                for c in func.calls])
        add_calls(module.file, [resolver.resolve(module, c) for c in module.module_calls])

        for record in module.import_records:
            target = resolver.resolve_import(record)
            if target is None:
                unresolved_imports += 1
                continue
            if target == module.file:
                continue  # `from . import x` dans un __init__.py qui se vise lui-même
            count, first = imports.get((module.file, target), (0, record.lineno))
            imports[(module.file, target)] = (count + 1, min(first, record.lineno))
    return ExtractionResult(modules, skipped, edges, unresolved, imports, unresolved_imports)

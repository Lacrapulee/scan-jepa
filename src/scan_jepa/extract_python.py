"""Extraction des fonctions et des appels d'un dépôt Python, via le module `ast`.

Analogie vision : `ast.parse` fait pour le code ce qu'une segmentation hiérarchique
fait pour une image. Le texte brut (les « pixels ») devient un arbre d'objets
emboîtés : module → classe → fonction → instruction. On récupère ici les régions
« fonction » et, pour chacune, la liste des appels qu'elle contient.

La résolution des appels est statique et « au mieux » :
  1. `f()`          → fonction `f` du même fichier (ou fonction imbriquée locale) ;
  2. `self.m()`     → méthode `m` de la classe englobante ;
  3. `x.f()`, `f()` → fonction d'un autre fichier, retrouvée via les imports.
Tout le reste (bibliothèques externes, appels sur des objets dont on ignore le type,
appels dynamiques) est seulement compté comme « non résolu ».
"""

from __future__ import annotations

import ast
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Dossiers jamais parcourus (environnements, caches, artefacts de build)
SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "__pycache__", "node_modules",
    "build", "dist", ".tox", ".nox", ".mypy_cache", ".pytest_cache", "site-packages",
}


# --------------------------------------------------------------------------- #
# Structures de données
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class RawCall:
    """Un appel tel qu'il est écrit dans le code, avant résolution.

    kind :
      - "name" : `f()`             → target = "f"
      - "self" : `self.m()`        → target = "m"
      - "attr" : `a.b.c()`         → target = "a.b.c"
      - "dynamic" : `x[0]()`, `f()()`… → impossible à résoudre statiquement
    """
    kind: str
    target: str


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
    functions: dict[str, FunctionInfo] = field(default_factory=dict)  # qualname → info
    classes: set[str] = field(default_factory=set)         # qualnames des classes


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


def _iter_body_calls(nodes: list[ast.stmt]):
    """Tous les `ast.Call` d'un corps de fonction, SANS descendre dans les
    fonctions/classes imbriquées (elles forment leurs propres nœuds)."""
    nested = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    # Le filtre s'applique dès le premier niveau : une instruction `def` du corps
    # est elle-même une définition imbriquée.
    stack: list[ast.AST] = [n for n in reversed(nodes) if not isinstance(n, nested)]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Call):
            yield node
        for child in reversed(list(ast.iter_child_nodes(node))):
            if not isinstance(child, nested):
                stack.append(child)


class _DefinitionVisitor:
    """Parcourt l'arbre et enregistre fonctions, classes et imports d'un module."""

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
        info.calls = [_classify_call(c, self_name) for c in _iter_body_calls(node.body)]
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
    """Table « nom local → cible » à partir de tous les imports du fichier.

    `import a.b`           → {"a": "a"}           (seul `a` est lié localement)
    `import a.b as z`      → {"z": "a.b"}
    `from a.b import f`    → {"f": "a.b.f"}
    `from .core import f`  → résolu par rapport au paquet courant
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    module.imports[alias.asname] = alias.name
                else:
                    root = alias.name.split(".")[0]
                    module.imports[root] = root
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:  # import relatif
                pkg_parts = _package_of(module).split(".") if _package_of(module) else []
                up = node.level - 1
                if up > len(pkg_parts):
                    continue  # import relatif qui sort du dépôt
                pkg_parts = pkg_parts[: len(pkg_parts) - up]
                base = ".".join(pkg_parts + ([base] if base else []))
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                module.imports[local] = f"{base}.{alias.name}" if base else alias.name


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
    return module


def iter_python_files(repo_root: Path):
    """Fichiers .py du dépôt, dans un ordre déterministe."""
    for dirpath, dirnames, filenames in os.walk(repo_root):
        # Tri + filtrage en place : os.walk ne descendra que dans ces dossiers
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
        )
        for name in sorted(filenames):
            if name.endswith(".py"):
                yield Path(dirpath) / name


# --------------------------------------------------------------------------- #
# Résolution des appels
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

    def resolve(self, module: ModuleInfo, func: FunctionInfo, call: RawCall) -> str | None:
        if call.kind == "name":
            return self._resolve_local_name(module, func, call.target)
        if call.kind == "self":
            if func.class_qualname:
                return self._lookup(module, f"{func.class_qualname}.{call.target}")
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

    def _resolve_local_name(self, module: ModuleInfo, func: FunctionInfo,
                            name: str) -> str | None:
        # 1) Fonction imbriquée visible depuis la portée courante :
        #    dans `a.b`, `f()` peut viser `a.b.f`, puis `a.f`.
        #    (on ne remonte pas dans les portées de classe : Python ne le fait pas)
        parts = func.qualname.split(".")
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


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #

@dataclass
class ExtractionResult:
    modules: list[ModuleInfo]
    skipped_files: list[str]
    # (appelant, appelé) → nombre de sites d'appel
    edges: dict[tuple[str, str], int]
    # ID de fonction → nombre d'appels non résolus
    unresolved: dict[str, int]

    @property
    def functions(self) -> list[FunctionInfo]:
        return [f for m in self.modules for f in m.functions.values()]


def extract_repo(repo_root: str | Path) -> ExtractionResult:
    repo_root = Path(repo_root).resolve()
    modules: list[ModuleInfo] = []
    skipped: list[str] = []
    for path in iter_python_files(repo_root):
        module = parse_file(repo_root, path)
        if module is None:
            skipped.append(path.relative_to(repo_root).as_posix())
        else:
            modules.append(module)

    resolver = CallResolver(modules)
    edges: dict[tuple[str, str], int] = {}
    unresolved: dict[str, int] = {}
    for module in modules:
        for func in module.functions.values():
            unresolved[func.id] = 0
            for call in func.calls:
                target = resolver.resolve(module, func, call)
                if target is None:
                    unresolved[func.id] += 1
                else:
                    key = (func.id, target)
                    edges[key] = edges.get(key, 0) + 1
    return ExtractionResult(modules, skipped, edges, unresolved)

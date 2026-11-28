"""Structures communes à tous les extracteurs de langage (Python, Rust, C/C++…).

Chaque extracteur produit un `LangExtraction` : des fonctions, des appels résolus,
des imports, des dépendances externes et des chaînes littérales. `graph.py`
fusionne ensuite les extractions de tous les langages en un seul graphe.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RawCall:
    """Un appel tel qu'il est écrit dans le code, avant résolution.

    kind :
      - "name"    : `f()`                    → target = "f"
      - "self"    : `self.m()`, `this->m()`  → target = "m"
      - "attr"    : `a.b.c()` (Python)       → target = "a.b.c"
      - "path"    : `a::b::f()` (Rust, C++)  → target = "a.b.f"
      - "method"  : `x.m()` sur un objet de type inconnu → target = "m"
      - "dynamic" : `x[0]()`, `(*fp)()`…     → impossible à résoudre statiquement
    """
    kind: str
    target: str


@dataclass(frozen=True)
class StrLit:
    """Une chaîne littérale (ou un chemin recollé à partir de littéraux).

    embeds : True si la chaîne désigne un fichier intégré au binaire à la
             compilation (`include_bytes!` en Rust).
    """
    value: str
    lineno: int
    embeds: bool = False


@dataclass
class FunctionNode:
    file: str                 # chemin relatif au dépôt, séparateurs « / »
    qualname: str             # ex. "Engine.run" ; séparateur interne « . »
    language: str             # "python", "rust", "c", "cpp"
    lineno: int
    end_lineno: int
    is_method: bool
    is_async: bool = False
    is_local: bool = False    # visible seulement dans son fichier (`static` en C)
    n_calls: int = 0
    n_overloads: int = 1      # surcharges C++, impl de traits Rust… fusionnées

    @property
    def id(self) -> str:
        """ID stable du nœud : `chemin/du/fichier::NomQualifié`."""
        return f"{self.file}::{self.qualname}"


# Résolution d'un appel, de la plus fiable à la moins fiable
RESOLUTION_RANK = {"scope": 0, "unique_name": 1}


@dataclass
class CallEdge:
    weight: int          # nombre de sites d'appel
    resolution: str      # "scope" (portée / import / chemin explicite) ou "unique_name"


def dependency_id(ecosystem: str, name: str) -> str:
    """ID d'une dépendance externe : `dep::py::os`, `dep::rs::serde`, `dep::c::stdio.h`."""
    return f"dep::{ecosystem}::{name}"


@dataclass
class LangExtraction:
    language: str
    # fichier analysé → l'analyse a-t-elle rencontré une erreur de syntaxe ?
    parse_errors: dict[str, bool] = field(default_factory=dict)
    functions: list[FunctionNode] = field(default_factory=list)
    # (appelant, appelé) → arête. L'appelant est une fonction, ou un fichier pour
    # le code exécuté hors de toute fonction.
    calls: dict[tuple[str, str], CallEdge] = field(default_factory=dict)
    # ID de fonction ou chemin de fichier → nombre d'appels non résolus
    unresolved: dict[str, int] = field(default_factory=dict)
    n_call_sites: int = 0
    # (fichier, cible) → (nombre, première ligne). Cible = fichier ou dep::…
    imports: dict[tuple[str, str], tuple[int, int]] = field(default_factory=dict)
    unresolved_imports: int = 0
    # dep::… → attributs (name, ecosystem, is_stdlib)
    dependencies: dict[str, dict] = field(default_factory=dict)
    # (ID source, fichier de la source, chaîne) — pour les arêtes `references`
    strings: list[tuple[str, str, StrLit]] = field(default_factory=list)
    # Nœuds et arêtes d'autres types (BuildStep, CIJob ; executes, reads,
    # writes, depends_on…) : id → attributs, (source, cible, type) → attributs
    extra_nodes: dict[str, dict] = field(default_factory=dict)
    extra_edges: dict[tuple[str, str, str], dict] = field(default_factory=dict)
    # Attributs à ajouter à des nœuds existants (File, Function…) : id → attributs
    node_attrs: dict[str, dict] = field(default_factory=dict)

    def bump_attrs(self, node_id: str, **counts: int) -> None:
        """Ajoute des compteurs à un nœud (ils s'additionnent)."""
        attrs = self.node_attrs.setdefault(node_id, {})
        for key, value in counts.items():
            attrs[key] = attrs.get(key, 0) + value

    def add_node(self, node_id: str, kind: str, **attrs) -> None:
        self.extra_nodes[node_id] = {"kind": kind, **attrs}

    def add_edge(self, source: str, target: str, kind: str, **attrs) -> None:
        """Arête générique ; une arête répétée voit son poids augmenter."""
        if source == target:
            return
        edge = self.extra_edges.get((source, target, kind))
        if edge is None:
            self.extra_edges[(source, target, kind)] = {"weight": 1, **attrs}
        else:
            edge["weight"] += 1

    def add_call(self, source: str, target: str, resolution: str) -> None:
        edge = self.calls.get((source, target))
        if edge is None:
            self.calls[(source, target)] = CallEdge(1, resolution)
        else:
            edge.weight += 1
            # On garde la résolution la plus fiable rencontrée
            if RESOLUTION_RANK[resolution] < RESOLUTION_RANK[edge.resolution]:
                edge.resolution = resolution

    def record_calls(self, source: str,
                     results: list[tuple[str, str] | None]) -> None:
        """Enregistre les appels d'une portée : (cible, résolution) ou None."""
        self.n_call_sites += len(results)
        self.unresolved[source] = (self.unresolved.get(source, 0)
                                   + sum(r is None for r in results))
        for r in results:
            if r is not None:
                self.add_call(source, *r)

    def add_import(self, source: str, target: str, lineno: int) -> None:
        if source == target:
            return
        count, first = self.imports.get((source, target), (0, lineno))
        self.imports[(source, target)] = (count + 1, min(first, lineno))

    def add_dependency(self, ecosystem: str, name: str, is_stdlib: bool) -> str:
        dep = dependency_id(ecosystem, name)
        self.dependencies.setdefault(
            dep, {"name": name, "ecosystem": ecosystem, "is_stdlib": is_stdlib})
        return dep

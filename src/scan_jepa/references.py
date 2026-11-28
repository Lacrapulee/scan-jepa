"""Arêtes `references` : une chaîne littérale du code qui désigne un fichier du dépôt.

Exemple (scénario xz-utils) : `open(os.path.join("tests", "files", "bad.xz"))`
relie la fonction qui contient cet appel au fichier binaire de test. L'analyse des
appels ne voit pas ce lien : c'est pourtant par là que passent beaucoup d'attaques
(un script qui lit une « donnée » qui est en réalité du code).

Trois règles, de la plus fiable à la moins fiable (attribut `match` de l'arête) :
  - "exact"    : chemin relatif à la racine du dépôt ;
  - "relative" : chemin relatif au dossier du fichier qui contient la chaîne ;
  - "suffix"   : fin de chemin (ex. "files/bad.xz" ou "bad.xz") qui ne désigne
                 qu'UN seul fichier du dépôt. Ambiguë → pas d'arête.
"""

from __future__ import annotations

import posixpath
from collections import defaultdict
from dataclasses import dataclass

from .extract_python import ExtractionResult

MAX_LITERAL_LEN = 512


@dataclass(frozen=True)
class Reference:
    source: str     # ID d'une fonction, ou chemin d'un fichier (code niveau module)
    target: str     # chemin du fichier visé (File ou Asset)
    match: str      # "exact" | "relative" | "suffix"
    lineno: int


class PathIndex:
    def __init__(self, paths: list[str]):
        self.paths = set(paths)
        self.by_basename: dict[str, list[str]] = defaultdict(list)
        for p in sorted(self.paths):
            self.by_basename[posixpath.basename(p)].append(p)

    def resolve(self, literal: str, from_file: str) -> tuple[str, str] | None:
        """Chaîne → (chemin visé, règle utilisée), ou None."""
        s = literal.strip()
        if (not s or len(s) > MAX_LITERAL_LEN or "\n" in s or "\x00" in s
                or "://" in s):
            return None
        s = s.replace("\\", "/")
        if s.startswith("/"):
            return None  # chemin absolu : hors du dépôt
        norm = posixpath.normpath(s)
        if norm in (".", ".."):
            return None

        if norm in self.paths:
            return self._keep(norm, "exact", from_file)

        relative = posixpath.normpath(posixpath.join(posixpath.dirname(from_file), s))
        if not relative.startswith("../") and relative in self.paths:
            return self._keep(relative, "relative", from_file)

        # Fin de chemin : on retire les « ../ » de tête, puis on exige soit un
        # dossier dans la chaîne, soit une extension (pour éviter "data", "test"…)
        while norm.startswith("../"):
            norm = norm[3:]
        last = posixpath.basename(norm)
        if "/" not in norm and "." not in last[1:]:
            return None
        candidates = [p for p in self.by_basename.get(last, [])
                      if p == norm or p.endswith("/" + norm)]
        if len(candidates) == 1:
            return self._keep(candidates[0], "suffix", from_file)
        return None

    @staticmethod
    def _keep(target: str, match: str, from_file: str) -> tuple[str, str] | None:
        # Un fichier qui cite son propre nom n'apporte aucune information
        return None if target == from_file else (target, match)


def find_references(result: ExtractionResult, repo_paths: list[str]) -> list[Reference]:
    index = PathIndex(repo_paths)
    refs: list[Reference] = []
    for module in result.modules:
        scopes = [(f.id, f.strings) for f in module.functions.values()]
        scopes.append((module.file, module.module_strings))
        for source_id, strings in scopes:
            for lit in strings:
                found = index.resolve(lit.value, module.file)
                if found:
                    refs.append(Reference(source_id, found[0], found[1], lit.lineno))
    return refs

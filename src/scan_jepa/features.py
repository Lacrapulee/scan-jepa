"""Étape 4 : graphe networkx → `HeteroData` (PyTorch Geometric) + features niveau 1.

Chaque nœud reçoit un vecteur de features, son « patch embedding » :
  - attributs numériques (tailles en log, compteurs, booléens, one-hot du langage…) ;
  - sac de tokens haché de son CONTENU (le code de la fonction, la recette…) :
    chaque token (identifiant découpé en sous-mots : load_payload → load, payload)
    est envoyé dans une case parmi N par une fonction de hachage stable. C'est
    l'équivalent d'un histogramme de couleurs : grossier mais rapide, sans
    modèle pré-entraîné. Un encodeur de code pourra le remplacer plus tard ;
  - features structurelles : degré du nœud pour chaque type d'arête (en log).

Anti-fuite : pour un fichier de CODE, la feature `File` ne contient pas le texte
du fichier (il est déjà porté par ses fonctions). Sinon, prédire une fonction
masquée reviendrait à recopier le nœud File voisin.
"""

from __future__ import annotations

import math
import re
import zlib
from collections import defaultdict
from pathlib import Path

import networkx as nx
import torch
from torch_geometric.data import HeteroData

NODE_TYPES = ["Function", "File", "Asset", "Dependency", "BuildStep", "CIJob"]
HASH_DIM = 256          # taille du sac de tokens haché
MAX_TOKENS = 4000       # tokens lus au plus par nœud
MAX_FILE_BYTES = 64 * 1024

FUNC_LANGS = ["python", "rust", "c", "cpp", "shell"]
FILE_LANGS = ["python", "rust", "c", "cpp", "shell", "make", "yaml", "github-actions",
              "toml", "json", "markdown", "rst", "text", "javascript", "typescript",
              "go", "m4", "automake", "autotools", "autoconf", "cmake", "ini",
              "dockerfile", "other"]
CODE_LANGS = {"python", "rust", "c", "cpp", "javascript", "typescript", "go"}
MAGICS = ["", "xz", "gzip", "bzip2", "zstd", "zip", "7z", "elf", "pe", "macho",
          "macho-fat/java-class", "wasm", "png", "jpeg", "gif", "pdf"]
ECOSYSTEMS = ["py", "rs", "c", "cmd", "gha", "docker"]
TOOLS = ["make", "github-actions", "cargo"]

# Attributs numériques par type : (nom, transformation)
LOG, BOOL, RAW = "log", "bool", "raw"
NUMERIC = {
    "Function": [("n_lines", LOG), ("n_calls", LOG), ("unresolved_calls", LOG),
                 ("n_overloads", LOG), ("is_async", BOOL), ("is_method", BOOL),
                 ("is_local", BOOL), ("n_eval", LOG), ("n_pipe_to_shell", LOG),
                 ("n_dynamic_commands", LOG)],
    "File": [("size", LOG), ("n_lines", LOG), ("entropy", RAW), ("is_test", BOOL),
             ("parse_error", BOOL), ("unresolved_calls", LOG), ("n_eval", LOG),
             ("n_pipe_to_shell", LOG), ("n_dynamic_commands", LOG)],
    "Asset": [("size", LOG), ("entropy", RAW), ("is_test", BOOL)],
    "Dependency": [("is_stdlib", BOOL)],
    "BuildStep": [("n_eval", LOG), ("n_pipe_to_shell", LOG), ("n_dynamic_commands", LOG),
                  ("untrusted_input_in_run", BOOL)],
    "CIJob": [("n_steps", LOG), ("trigger_pull_request_target", BOOL),
              ("permissions_write", BOOL)],
}
ONE_HOT = {
    "Function": [("language", FUNC_LANGS)],
    "File": [("language", FILE_LANGS)],
    "Asset": [("magic", MAGICS)],
    "Dependency": [("ecosystem", ECOSYSTEMS)],
    "BuildStep": [("tool", TOOLS)],
    "CIJob": [],
}

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]{1,3}")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def tokenize(text: str) -> list[str]:
    """ "loadPayload(x_y)" → ["loadpayload", "load", "payload", "(", "x_y", "x", "y", ")"]
    Le mot entier ET ses sous-mots : les deux portent du sens."""
    out = []
    for tok in _IDENT.findall(text):
        if len(out) >= MAX_TOKENS:
            break
        low = tok.lower()
        out.append(low)
        if tok[0].isalpha() or tok[0] == "_":
            parts = [p.lower() for chunk in tok.split("_") for p in _CAMEL.findall(chunk)]
            if len(parts) > 1:
                out.extend(parts)
    return out


def hashed_bag(tokens: list[str], dim: int = HASH_DIM) -> list[float]:
    """Sac de tokens haché et signé (« hashing trick »), en log puis normalisé.
    crc32 est stable d'une exécution à l'autre, contrairement à hash()."""
    vec = [0.0] * dim
    for tok in tokens:
        h = zlib.crc32(tok.encode("utf-8", "replace"))
        vec[h % dim] += 1.0 if (h >> 16) & 1 else -1.0
    vec = [math.copysign(math.log1p(abs(v)), v) for v in vec]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _transform(value, how: str) -> float:
    value = float(value or 0)
    if how == LOG:
        return math.log1p(max(value, 0.0))
    if how == RAW:
        return value / 8.0  # entropie ∈ [0, 8]
    return 1.0 if value else 0.0


class _SourceCache:
    """Lit chaque fichier une fois (lignes de texte, octets des assets)."""

    def __init__(self, repo_root: Path):
        self.root = repo_root
        self.lines: dict[str, list[str]] = {}

    def get_lines(self, rel: str) -> list[str]:
        if rel not in self.lines:
            try:
                data = (self.root / rel).read_bytes()[: 4 * 1024 * 1024]
                self.lines[rel] = data.decode("utf-8", "replace").splitlines()
            except OSError:
                self.lines[rel] = []
        return self.lines[rel]

    def span(self, rel: str, start: int, end: int) -> str:
        return "\n".join(self.get_lines(rel)[max(start - 1, 0):end])

    def byte_histogram(self, rel: str, bins: int = 16) -> list[float]:
        try:
            data = (self.root / rel).read_bytes()[:MAX_FILE_BYTES]
        except OSError:
            return [0.0] * bins
        counts = [0] * bins
        for b in data:
            counts[b * bins // 256] += 1
        total = max(len(data), 1)
        return [c / total for c in counts]


def _content_text(node: str, data: dict, cache: _SourceCache) -> str:
    """Texte dont on fait le sac de tokens, selon le type de nœud."""
    kind = data["kind"]
    if kind == "Function":
        return cache.span(data["file"], data["lineno"], data["end_lineno"])
    if kind == "File":
        path_text = node.replace("/", " ").replace(".", " ")
        if data.get("language") in CODE_LANGS:
            return path_text  # anti-fuite : le contenu est dans les fonctions
        return path_text + "\n" + "\n".join(cache.get_lines(node))[:MAX_FILE_BYTES]
    if kind == "Asset":
        return node.replace("/", " ").replace(".", " ")
    if kind == "Dependency":
        return data.get("name", node)
    if kind == "BuildStep":
        # La recette / le step : quelques lignes à partir de la définition
        lineno = data.get("lineno", 1)
        return f"{data.get('target', '')} {data.get('uses', '')}\n" + \
            cache.span(data["file"], lineno, lineno + 20)
    if kind == "CIJob":
        return f"{data.get('job', '')} {data.get('runs_on', '')} {data.get('triggers', '')}"
    return node


def edge_types_of(graph: nx.MultiDiGraph) -> list[tuple[str, str, str]]:
    types = {(graph.nodes[u]["kind"], k, graph.nodes[v]["kind"])
             for u, v, k in graph.edges(keys=True)}
    return sorted(types)


def graph_to_heterodata(graph: nx.MultiDiGraph, repo_root: str | Path) -> HeteroData:
    """Convertit le graphe du dépôt en HeteroData avec features.

    Les arêtes sont ajoutées dans les deux sens (`rev_<relation>`) : un GNN
    transmet l'information le long des arêtes, et on veut qu'elle circule aussi
    de l'appelé vers l'appelant, du fichier lu vers le lecteur…"""
    cache = _SourceCache(Path(repo_root))
    by_type: dict[str, list[str]] = defaultdict(list)
    for node, data in graph.nodes(data=True):
        by_type[data["kind"]].append(node)
    index = {t: {n: i for i, n in enumerate(sorted(nodes))} for t, nodes in by_type.items()}

    # Degrés par type d'arête (entrant / sortant) : features structurelles
    relations = sorted({k for _, _, k in graph.edges(keys=True)})
    degree: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    edges: dict[tuple[str, str, str], list[list[int]]] = defaultdict(lambda: [[], []])
    for u, v, k in graph.edges(keys=True):
        tu, tv = graph.nodes[u]["kind"], graph.nodes[v]["kind"]
        edges[(tu, k, tv)][0].append(index[tu][u])
        edges[(tu, k, tv)][1].append(index[tv][v])
        degree[u][k][1] += 1
        degree[v][k][0] += 1

    data = HeteroData()
    for t in NODE_TYPES:
        nodes = sorted(by_type.get(t, []))
        if not nodes:
            continue
        rows = []
        for n in nodes:
            attrs = graph.nodes[n]
            row = [_transform(attrs.get(name), how) for name, how in NUMERIC[t]]
            for attr, values in ONE_HOT[t]:
                row += [1.0 if attrs.get(attr) == v else 0.0 for v in values]
            if t == "Asset":
                row += cache.byte_histogram(n)
            row += [math.log1p(degree[n][rel][d]) for rel in ALL_RELATIONS for d in (0, 1)]
            row += hashed_bag(tokenize(_content_text(n, attrs, cache)))
            rows.append(row)
        data[t].x = torch.tensor(rows, dtype=torch.float32)
        data[t].node_ids = nodes  # pour retrouver un nœud à partir de son index
    for (tu, k, tv), (src, dst) in edges.items():
        ei = torch.tensor([src, dst], dtype=torch.long)
        data[tu, k, tv].edge_index = ei
        data[tv, f"rev_{k}", tu].edge_index = ei.flip(0)
    data.relations = relations
    return data


ALL_RELATIONS = ["calls", "contains", "imports", "references", "executes", "reads",
                 "writes", "depends_on"]


def feature_dim(node_type: str) -> int:
    """Dimension des features d'un type de nœud (identique pour tous les dépôts)."""
    dim = len(NUMERIC[node_type]) + sum(len(v) for _, v in ONE_HOT[node_type])
    if node_type == "Asset":
        dim += 16
    return dim + 2 * len(ALL_RELATIONS) + HASH_DIM

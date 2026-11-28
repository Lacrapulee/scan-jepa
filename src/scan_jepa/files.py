"""Inventaire des fichiers d'un dépôt : texte (File) ou binaire (Asset), avec features.

Analogie vision pour l'entropie : on calcule l'histogramme des 256 valeurs d'octets
du fichier, comme l'histogramme des niveaux de gris d'une image, puis son entropie
de Shannon (en bits par octet, entre 0 et 8).
  - texte / code      : histogramme piqué → ~4 à 5 bits
  - compressé/chiffré : histogramme plat (« bruit blanc ») → ~8 bits
Une entropie élevée n'est pas suspecte en soi (un .xz légitime est à ~8 bits) :
c'est une feature parmi d'autres pour le modèle.
"""

from __future__ import annotations

import logging
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Dossiers jamais parcourus (environnements, caches, artefacts de build).
# Les autres dossiers cachés (.github, .circleci…) SONT parcourus : ils contiennent
# la CI, que l'on analysera à l'étape 3.
SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "__pycache__", "node_modules",
    "build", "dist", ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "site-packages",
}

# Même règle que Git : un octet nul dans les 8000 premiers octets → binaire
BINARY_SNIFF_LEN = 8000
# Au-delà, on ne lit que le début du fichier pour l'entropie (garde-fou mémoire)
MAX_READ = 32 * 1024 * 1024

# Signatures de format (« magic numbers ») reconnues aux premiers octets
MAGIC_SIGNATURES: list[tuple[bytes, str]] = [
    (b"\xfd7zXZ\x00", "xz"),
    (b"\x1f\x8b", "gzip"),
    (b"BZh", "bzip2"),
    (b"\x28\xb5\x2f\xfd", "zstd"),
    (b"PK\x03\x04", "zip"),
    (b"7z\xbc\xaf\x27\x1c", "7z"),
    (b"\x7fELF", "elf"),
    (b"MZ", "pe"),
    (b"\xcf\xfa\xed\xfe", "macho"),
    (b"\xca\xfe\xba\xbe", "macho-fat/java-class"),
    (b"\x00asm", "wasm"),
    (b"\x89PNG", "png"),
    (b"\xff\xd8\xff", "jpeg"),
    (b"GIF8", "gif"),
    (b"%PDF", "pdf"),
]

EXT_LANGUAGE = {
    ".py": "python", ".pyi": "python",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell",
    ".yml": "yaml", ".yaml": "yaml",
    ".toml": "toml", ".json": "json", ".cfg": "ini", ".ini": "ini",
    ".md": "markdown", ".rst": "rst", ".txt": "text",
    ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp",
    ".js": "javascript", ".ts": "typescript", ".go": "go", ".rs": "rust",
    ".m4": "m4", ".am": "automake", ".in": "autotools", ".ac": "autoconf",
    ".cmake": "cmake",
}
NAME_LANGUAGE = {
    "Makefile": "make", "makefile": "make", "GNUmakefile": "make",
    "Dockerfile": "dockerfile", "CMakeLists.txt": "cmake",
    "configure": "shell",
}

TEST_DIR_NAMES = {"test", "tests", "testing", "testdata", "test_data", "fixtures"}


@dataclass
class RepoFile:
    path: str          # chemin relatif au dépôt, séparateurs « / » (= ID du nœud)
    size: int          # en octets
    is_binary: bool
    entropy: float     # bits par octet, dans [0, 8]
    n_lines: int       # 0 pour un binaire
    language: str      # "python", "shell"… ; "binary" pour un Asset ; "other" sinon
    magic: str         # format reconnu ("xz", "elf"…) ou "" si aucun
    is_test: bool

    @property
    def kind(self) -> str:
        return "Asset" if self.is_binary else "File"


def shannon_entropy(data: bytes) -> float:
    """Entropie de Shannon de l'histogramme des octets, en bits par octet."""
    if not data:
        return 0.0
    n = len(data)
    return -sum(c / n * math.log2(c / n) for c in Counter(data).values())


def is_binary(data: bytes) -> bool:
    return b"\x00" in data[:BINARY_SNIFF_LEN]


def detect_magic(data: bytes) -> str:
    for signature, name in MAGIC_SIGNATURES:
        if data.startswith(signature):
            return name
    return ""


def detect_language(rel_path: str) -> str:
    name = rel_path.rsplit("/", 1)[-1]
    if name in NAME_LANGUAGE:
        return NAME_LANGUAGE[name]
    if rel_path.startswith(".github/workflows/"):
        return "github-actions"
    return EXT_LANGUAGE.get(os.path.splitext(name)[1].lower(), "other")


def is_test_path(rel_path: str) -> bool:
    parts = rel_path.split("/")
    name = parts[-1]
    return (any(p.lower() in TEST_DIR_NAMES for p in parts[:-1])
            or name.startswith("test_") or name.endswith(("_test.py", "_test.go")))


def iter_repo_files(repo_root: Path):
    """Tous les fichiers du dépôt, dans un ordre déterministe."""
    for dirpath, dirnames, filenames in os.walk(repo_root):
        # Tri + filtrage en place : os.walk ne descendra que dans ces dossiers
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            yield Path(dirpath) / name


def scan_file(repo_root: Path, path: Path) -> RepoFile | None:
    rel_path = path.relative_to(repo_root).as_posix()
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            data = f.read(MAX_READ)
    except OSError as exc:
        logger.warning("Fichier illisible (%s) : %s", type(exc).__name__, rel_path)
        return None
    magic = detect_magic(data)
    # Un format binaire reconnu l'emporte sur la règle de l'octet nul : un PDF
    # (ou un .ai) peut n'avoir aucun octet nul dans ses 8000 premiers octets.
    binary = is_binary(data) or bool(magic)
    if binary:
        n_lines = 0
    else:
        n_lines = data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
    return RepoFile(
        path=rel_path,
        size=size,
        is_binary=binary,
        entropy=round(shannon_entropy(data), 4),
        n_lines=n_lines,
        language="binary" if binary else detect_language(rel_path),
        magic=magic,
        is_test=is_test_path(rel_path),
    )


def scan_repo(repo_root: str | Path) -> list[RepoFile]:
    repo_root = Path(repo_root).resolve()
    files = []
    for path in iter_repo_files(repo_root):
        info = scan_file(repo_root, path)
        if info is not None:
            files.append(info)
    return files

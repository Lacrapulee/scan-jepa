"""Tests de l'inventaire des fichiers : texte/binaire, entropie, magic, langage."""

from pathlib import Path

import pytest

from scan_jepa.files import (
    detect_language, detect_magic, is_binary, is_test_path, scan_repo, shannon_entropy,
)

MINI_REPO = Path(__file__).parent / "fixtures" / "mini_repo"


def test_entropy_bounds():
    assert shannon_entropy(b"") == 0.0
    assert shannon_entropy(b"a" * 1000) == 0.0                 # histogramme = 1 pic
    assert shannon_entropy(bytes(range(256)) * 4) == pytest.approx(8.0)  # plat
    assert shannon_entropy(b"ab" * 500) == pytest.approx(1.0)  # 2 valeurs équiprobables


def test_is_binary():
    assert is_binary(b"\x00abc")
    assert not is_binary("é texte UTF-8\n".encode())


@pytest.mark.parametrize("data, expected", [
    (b"\xfd7zXZ\x00rest", "xz"),
    (b"\x7fELF\x02", "elf"),
    (b"\x89PNG\r\n", "png"),
    (b"hello", ""),
])
def test_detect_magic(data, expected):
    assert detect_magic(data) == expected


@pytest.mark.parametrize("path, expected", [
    ("a/b.py", "python"),
    ("build-aux/x.m4", "m4"),
    ("Makefile", "make"),
    ("sub/Makefile.am", "automake"),
    (".github/workflows/ci.yml", "github-actions"),
    ("conf.yaml", "yaml"),
    ("LICENSE", "other"),
])
def test_detect_language(path, expected):
    assert detect_language(path) == expected


@pytest.mark.parametrize("path, expected", [
    ("tests/files/bad.xz", True),
    ("src/test_x.py", True),
    ("pkg/core.py", False),
    ("contest/a.py", False),   # « contest » contient « test » mais n'est pas un dossier de test
])
def test_is_test_path(path, expected):
    assert is_test_path(path) == expected


def test_magic_without_null_byte_is_asset(tmp_path):
    # Cas réel (logo .ai de `requests`) : PDF compressé sans octet nul au début
    (tmp_path / "logo.ai").write_bytes(b"%PDF-1.5\n" + bytes(range(1, 256)) * 40)
    (f,) = scan_repo(tmp_path)
    assert f.kind == "Asset" and f.magic == "pdf" and f.n_lines == 0


def test_scan_mini_repo():
    files = {f.path: f for f in scan_repo(MINI_REPO)}
    assert set(files) == {
        "README.md", "broken.py", "main.py",
        "pkg/__init__.py", "pkg/core.py", "pkg/settings.toml", "pkg/utils.py",
        "scripts/prepare.py", "tests/files/bad.xz",
        "native/rust/Cargo.toml", "native/rust/src/lib.rs",
        "native/rust/src/engine.rs", "native/rust/src/util.rs",
        "native/cpp/util.h", "native/cpp/util.c", "native/cpp/main.cpp",
        "native/rust/build.rs", "Makefile", "build.sh", "scripts/env.sh",
        ".github/workflows/ci.yml", ".github/actions/setup/action.yml",
    }
    bad = files["tests/files/bad.xz"]
    assert bad.kind == "Asset" and bad.is_binary
    assert bad.magic == "xz" and bad.size == 1024 and bad.is_test
    assert bad.entropy > 7.5          # quasi aléatoire
    readme = files["README.md"]
    assert readme.kind == "File" and readme.language == "markdown"
    assert readme.n_lines == 3 and readme.entropy < 5.5

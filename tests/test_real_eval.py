"""Tests de l'évaluation sur une vraie attaque (rang des commits malveillants)."""

import pytest

pytest.importorskip("torch")

from scan_jepa.real_eval import ranks  # noqa: E402


def test_ranks_percentile_and_ties():
    rows = [{"sha": f"{i:012d}", "s": float(i)} for i in range(10)]
    out = ranks(rows, "s", ["000000000009abcdef", "000000000000"])
    assert out["000000000009"] == {"rang": 1, "sur": 10, "percentile": 0.1}
    assert out["000000000000"]["rang"] == 10
    rows.append({"sha": "x" * 12, "s": 9.0})  # ex aequo : on compte pessimiste
    assert ranks(rows, "s", ["000000000009"])["000000000009"]["rang"] == 2


def test_build_files_in_txt_are_not_documentation():
    """CMakeLists.txt (sabotage Landlock de xz) et requirements.txt sont du code."""
    from scan_jepa.triage_eval import is_doc_path, node_is_doc
    assert not is_doc_path("CMakeLists.txt")
    assert not is_doc_path("src/liblzma/CMakeLists.txt")
    assert not is_doc_path("requirements-dev.txt")
    assert not node_is_doc("CMakeLists.txt")
    assert is_doc_path("README.md") and is_doc_path("doc/notes.txt")
    assert is_doc_path("THANKS.txt")

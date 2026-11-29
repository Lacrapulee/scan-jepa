"""Tests de la construction des exemples de commits (étape 8a)."""

import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
if shutil.which("git") is None:
    pytest.skip("git absent", allow_module_level=True)

from scan_jepa.commit_dataset import (  # noqa: E402
    SIGNATURE_FEATURES, build_repo, informative, kept_columns,
)
from scan_jepa.features import NUMERIC, hashed_bag, tokenize  # noqa: E402
from scan_jepa.history import build_history  # noqa: E402

from test_history import _commit, _git  # noqa: E402


class FakeEmbedder:
    """Sac de tokens complété à 768 dimensions (rapide, sans modèle)."""
    max_tokens = 256

    def embed(self, texts):
        bags = torch.tensor([hashed_bag(tokenize(t)) for t in texts], dtype=torch.float32)
        return torch.cat([bags, torch.zeros(len(texts), 512)], 1)


@pytest.fixture()
def history(tmp_path):
    r = tmp_path / "toy"
    r.mkdir()
    _git(r, "init", "-q")
    _commit(r, {"m.py": "import os\n\ndef f(x):\n    y = x + 1\n    return y\n\n"
                        "def h():\n    return f(2)\n"}, "initial")
    _commit(r, {"m.py": "import os\n\ndef f(x):\n    y = x + 1\n    os.system('id')\n"
                        "    return y\n\ndef h():\n    return f(2)\n"}, "Run id for debugging")
    _commit(r, {"README.md": "Docs\n"}, "docs")
    _commit(r, {"n.py": "def g():\n    a = 1\n    return a\n"}, "Add helper g")
    out = tmp_path / "hist"
    build_history(r, out, n=10, mode="no-merges", snapshot_every=1)
    return out / "toy"


def test_samples_have_pyramid_targets_and_intent(history, tmp_path):
    stats = build_repo(history, tmp_path / "ds", FakeEmbedder())
    data = torch.load(tmp_path / "ds" / "samples.pt", weights_only=False)
    samples = data["samples"]
    assert stats["samples"] == len(samples) == 2  # le commit de docs n'a pas de cible
    s = next(x for x in samples if x["message"] == "Run id for debugging")
    a, b = s["win_slice"]
    assert b - a == len(s["win_scale"]) == len(s["win_anchor"]) > 0
    assert set(s["win_scale"].tolist()) <= {0, 1, 2, 3}
    # L'ordre BFS commence par les ancres, sans doublon
    order = s["bfs"].tolist()
    assert order[: len(s["anchors"])] == s["anchors"] and len(set(order)) == len(order)
    assert data["messages"].shape == (2, 768) and data["windows"].shape[1] == 768
    assert s["informative"]


def test_new_function_is_anchored_to_its_file(history, tmp_path):
    build_repo(history, tmp_path / "ds", FakeEmbedder())
    data = torch.load(tmp_path / "ds" / "samples.pt", weights_only=False)
    s = next(x for x in data["samples"] if x["message"] == "Add helper g")
    snap = torch.load(tmp_path / "ds" / f"snap_{s['snapshot']}.pt", weights_only=False)
    # n.py n'existe pas dans le parent : ancré sur les fichiers existants du
    # même dossier (m.py et README.md, à la racine)
    files = snap["offsets"]["File"]
    assert s["anchors"] and all(files <= a < snap["total"] for a in s["anchors"])


def test_signature_counters_are_removed():
    for t, cols in NUMERIC.items():
        kept = [NUMERIC[t][i][0] for i in kept_columns(t)]
        assert not set(kept) & SIGNATURE_FEATURES


def test_informative_messages():
    assert informative("Add support for nested progress bars")
    assert not informative("wip") and not informative("fix") and not informative("typo.")

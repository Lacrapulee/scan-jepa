"""Tests de la tête Deep SAD (étape 9)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from scan_jepa.sad_head import SADHead, auc, commit_score, train_sad  # noqa: E402


def _commits(n, shift, rng, windows=6, dim=16):
    return [torch.randn(windows, dim, generator=rng) + shift for _ in range(n)]


def test_sad_separates_labeled_anomalies_with_mil():
    """Commits positifs : UNE seule fenêtre anormale parmi 6 (étiquette faible)."""
    g = torch.Generator().manual_seed(0)
    normal = _commits(200, 0.0, g)
    anomal = []
    for c in _commits(40, 0.0, g):
        c[0] += 4.0  # une seule fenêtre déviante
        anomal.append(c)
    cpu = torch.device("cpu")
    head = train_sad(normal, anomal[:30], cpu, steps=400)
    test_n = [commit_score(head, c) for c in _commits(50, 0.0, g)]
    test_a = [commit_score(head, c) for c in anomal[30:]]
    assert auc(test_a, test_n) > 0.9


def test_head_has_no_bias_and_center_is_set():
    head = SADHead(8)
    assert all(not isinstance(m, torch.nn.Linear) or m.bias is None for m in head.net)
    head.init_center(torch.randn(50, 8))
    assert (head.center.abs() >= 0.1 - 1e-6).all()




def test_window_features_on_toy_history(tmp_path):
    from scan_jepa.commit_dataset import build_repo
    from scan_jepa.commit_jepa import CommitJEPA, CommitSet
    from scan_jepa.history import build_history
    from scan_jepa.sad_head import window_features
    from test_commit_dataset import FakeEmbedder, _commit, _git
    r = tmp_path / "toy"
    r.mkdir()
    _git(r, "init", "-q")
    _commit(r, {"m.py": "def f(x):\n    return x\n"}, "initial import")
    _commit(r, {"m.py": "def f(x):\n    y = x * 2\n    return y\n"}, "Double the value")
    _commit(r, {"m.py": "def f(x):\n    y = x * 2\n    print(y)\n    return y\n"}, "Print it")
    build_history(r, tmp_path / "hist", n=10, mode="no-merges", snapshot_every=1)
    build_repo(tmp_path / "hist" / "toy", tmp_path / "ds" / "toy", FakeEmbedder())
    cset = CommitSet(tmp_path / "ds")
    model = CommitJEPA(hidden=32, gnn_layers=1, pred_layers=1, hypotheses=2, intent=True)
    feats = window_features(model, cset, 4096, torch.device("cpu"))
    assert set(feats) == set(cset.items)
    assert all(f.shape[1] == 32 + 768 + 1 for f in feats.values())

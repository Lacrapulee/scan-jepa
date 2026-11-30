"""Tests de la normalisation par l'erreur attendue (piste B)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from scan_jepa.commit_eval import jepa_scores  # noqa: E402
from scan_jepa.commit_jepa import CommitJEPA, CommitSet, kmeans_baseline, train_targets  # noqa: E402
from scan_jepa.commit_norm import ErrorHead, gaussian_nll, train_error_head, zscore  # noqa: E402

from test_commit_jepa import cset  # noqa: E402,F401  (fixtures)
from test_commit_dataset import history  # noqa: E402,F401


def test_zscore_is_relative_to_expected_error():
    d = torch.tensor([0.1, 0.4])
    mu = torch.log(torch.tensor([0.1, 0.4]))
    z = zscore(d, mu, torch.zeros(2))
    assert torch.allclose(z, torch.zeros(2), atol=1e-5)  # erreur habituelle → z = 0
    z_hi = zscore(torch.tensor([0.4]), torch.log(torch.tensor([0.1])), torch.zeros(1))
    assert float(z_hi) > 1


def test_head_learns_and_scores_have_all_channels(cset):  # noqa: F811
    torch.manual_seed(0)
    model = CommitJEPA(hidden=32, gnn_layers=1, pred_layers=1, hypotheses=2)
    cpu = torch.device("cpu")
    head, losses = train_error_head(model, cset, 4096, cpu, steps=60, batch=2, lr=1e-2)
    assert isinstance(head, ErrorHead)
    assert sum(losses[-10:]) / 10 < sum(losses[:10]) / 10
    t, s = train_targets(cset)
    js = jepa_scores(model, cset, 4096, cpu, centers=kmeans_baseline(t, s, 2), head=head)
    for v in js.values():
        assert set(v) == {"jepa", "jlocal", "jrel", "jz"}
        assert len({len(x) for x in v.values()}) == 1


def test_gaussian_nll_prefers_true_mean():
    x = torch.randn(1000) * 0.5 + 2
    good = gaussian_nll(x, torch.full_like(x, 2.0), torch.full_like(x, -0.69))
    bad = gaussian_nll(x, torch.zeros_like(x), torch.full_like(x, -0.69))
    assert good < bad

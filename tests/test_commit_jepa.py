"""Tests du JEPA de contexte multi-échelle (étape 8b)."""

import random
import shutil

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
if shutil.which("git") is None:
    pytest.skip("git absent", allow_module_level=True)

from scan_jepa.commit_dataset import build_repo  # noqa: E402
from scan_jepa.commit_jepa import (  # noqa: E402
    PYRAMID, CommitJEPA, CommitSet, distances, kmeans_baseline, make_ball, snap_dim,
    train_targets, wta_loss,
)

from test_commit_dataset import FakeEmbedder, history  # noqa: E402,F401  (fixture)


@pytest.fixture()
def cset(history, tmp_path):  # noqa: F811
    build_repo(history, tmp_path / "ds" / "toy", FakeEmbedder())
    return CommitSet(tmp_path / "ds")


def test_snapshot_dims_match_model(cset):
    repo, smp = cset.sample(cset.items[0])
    snap = cset.store.get(repo["dir"] / f"snap_{smp['snapshot']}.pt")
    for t, x in snap["x"].items():
        assert x.shape[1] == snap_dim(t)


def test_ball_is_bfs_prefix_with_internal_edges(cset):
    repo, smp = cset.sample(cset.items[0])
    snap = cset.store.get(repo["dir"] / f"snap_{smp['snapshot']}.pt")
    ball = make_ball(snap, smp["bfs"], 2)
    assert ball["size"] == min(2, len(smp["bfs"]))
    assert ball["edges"].numel() == 0 or int(ball["edges"].max()) < ball["size"]
    # Chaque nœud de la boule a exactement une ligne de features
    assert sum(len(s) for s, _ in ball["feats"].values()) == ball["size"]
    # Le nœud local 0 est la première ancre
    assert int(ball["pos"][smp["anchors"][0]]) == 0


def test_pyramid_is_prefix_mean(cset):
    model = CommitJEPA(hidden=32, gnn_layers=1, pred_layers=1, hypotheses=2)
    b = cset.batch(cset.items, 4096)
    h = torch.randn(b["num_nodes"], 32)
    pyr = model.pyramid(h, b) - model.level.weight[None]
    s0, n0 = int(b["ball_start"][0]), int(b["ball_size"][0])
    for j, k in enumerate(PYRAMID):
        m = min(2 ** k, n0)
        assert torch.allclose(pyr[0, j], h[s0:s0 + m].mean(0), atol=1e-5)


def test_forward_shapes_and_level_mask(cset):
    torch.manual_seed(0)
    model = CommitJEPA(hidden=32, gnn_layers=1, pred_layers=1, hypotheses=3)
    b = cset.batch(cset.items, 4096)
    pred = model(b)
    assert pred.shape == (len(b["target"]), 3, 768)
    assert torch.allclose(pred.norm(dim=-1), torch.ones(pred.shape[:2]), atol=1e-4)
    # Tronquer la pyramide change la prédiction (les niveaux masqués sont ignorés)
    local = model(b, torch.zeros_like(b["scale"]))
    assert not torch.allclose(local, pred)


def test_overfits_and_beats_context_free_baseline(cset):
    """Sur deux commits, le modèle doit apprendre ses cibles mieux que k-means."""
    torch.manual_seed(0)
    model = CommitJEPA(hidden=64, gnn_layers=2, pred_layers=1, hypotheses=2)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    b = cset.batch(cset.items, 4096)
    first = None
    for _ in range(150):
        loss = wta_loss(distances(model(b), b["target"]))
        first = first if first is not None else float(loss.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        d = distances(model(b), b["target"]).min(1).values.mean()
    t, s = train_targets(cset)
    centers = kmeans_baseline(t, s, 1)
    base = distances(centers[b["scale"]], b["target"]).min(1).values.mean()
    assert float(d) < first and float(d) < float(base)


def test_window_subsampling(cset):
    b = cset.batch(cset.items, 4096, max_windows=1, rng=random.Random(0))
    assert len(b["target"]) == len(cset.items)


def test_intent_token_changes_prediction_only_with_a_message(cset):
    """Étape 8c : le message modifie la prédiction ; sans message (ou masqué),
    on retrouve le jeton « pas d'intention »."""
    torch.manual_seed(0)
    model = CommitJEPA(hidden=32, gnn_layers=1, pred_layers=1, hypotheses=2, intent=True)
    with torch.no_grad():
        model.no_intent.normal_()
    b = cset.batch(cset.items, 4096)
    assert b["has_msg"].all()  # les deux messages du dépôt jouet sont informatifs
    with_msg, without = model(b), model(b, use_intent=False)
    assert not torch.allclose(with_msg, without)
    none = cset.batch(cset.items, 4096, messages=[None] * len(cset.items))
    assert not none["has_msg"].any()
    assert torch.allclose(model(none), without, atol=1e-5)


def test_validate_reports_intent_gains(cset):
    from scan_jepa.commit_jepa import validate
    model = CommitJEPA(hidden=32, gnn_layers=1, pred_layers=1, hypotheses=2, intent=True)
    t, s = train_targets(cset)
    out = validate(model, cset, cset.items, kmeans_baseline(t, s, 2), 4096,
                   torch.device("cpu"))
    assert {"val_nointent", "msg_gain", "swap_gain"} <= set(out)

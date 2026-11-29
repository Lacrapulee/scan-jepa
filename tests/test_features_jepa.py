"""Tests de l'export HeteroData (étape 4) et du JEPA (étape 6)."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from scan_jepa.features import (  # noqa: E402
    HASH_DIM, NODE_TYPES, feature_dim, graph_to_heterodata, hashed_bag, tokenize,
)
from scan_jepa.graph import graph_from_repo  # noqa: E402
from scan_jepa.jepa import GraphJEPA, auc, sample_block_mask  # noqa: E402

MINI_REPO = Path(__file__).parent / "fixtures" / "mini_repo"


@pytest.fixture(scope="module")
def data():
    return graph_to_heterodata(graph_from_repo(MINI_REPO), MINI_REPO)


def test_tokenize_splits_identifiers():
    toks = tokenize("loadPayload(x_y)")
    assert {"loadpayload", "load", "payload", "x_y", "x", "y", "("} <= set(toks)


def test_hashed_bag_is_stable_and_normalized():
    a, b = hashed_bag(["eval", "curl"]), hashed_bag(["eval", "curl"])
    assert a == b and len(a) == HASH_DIM
    assert abs(sum(v * v for v in a) - 1.0) < 1e-6
    assert hashed_bag(["eval"]) != hashed_bag(["print"])


def test_heterodata_shapes(data):
    for t in data.node_types:
        assert data[t].x.shape == (len(data[t].node_ids), feature_dim(t))
    assert set(data.node_types) <= set(NODE_TYPES)
    # Chaque relation existe dans les deux sens
    for (s, rel, d) in data.edge_types:
        if not rel.startswith("rev_"):
            assert (d, f"rev_{rel}", s) in data.edge_types


def test_code_file_does_not_leak_function_content(data):
    """Le nœud File d'un fichier de code ne doit pas contenir le texte de ses
    fonctions (sinon le JEPA recopierait le voisin au lieu de prédire)."""
    files = data["File"].node_ids
    i = files.index("pkg/core.py")
    bag = data["File"].x[i, -HASH_DIM:]
    path_only = torch.tensor(hashed_bag(tokenize("pkg core py")))
    assert torch.allclose(bag, path_only, atol=1e-6)


def test_block_mask_ratio():
    num = {"Function": 600, "File": 400}
    offsets = {"Function": 0, "File": 600}
    ring = torch.arange(1000)
    homo = torch.stack([ring, (ring + 1) % 1000])
    mask = sample_block_mask(num, homo, offsets, torch.Generator().manual_seed(0))
    ratio = (mask["Function"].sum() + mask["File"].sum()) / 1000
    assert 0.03 <= float(ratio) <= 0.3


def test_auc():
    assert auc(torch.tensor([3.0, 4.0]), torch.tensor([1.0, 2.0])) == 1.0
    assert auc(torch.tensor([1.0]), torch.tensor([2.0])) == 0.0


def test_training_smoke(tmp_path, data):
    """Trois pas d'entraînement sur le mini-dépôt : la perte est finie et les
    poids de l'encodeur cible suivent (EMA) ceux du contexte."""
    from scan_jepa.train import main as train_main
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    data.repo = "mini"
    torch.save(data, graphs / "mini.pt")
    run = tmp_path / "run"
    assert train_main([str(graphs), "--run", str(run), "--steps", "3", "--val-every", "3",
                       "--warmup", "1", "--hidden", "32", "--layers", "2"]) == 0
    log = (run / "log.csv").read_text(encoding="utf-8").splitlines()
    assert len(log) == 2 and "nan" not in log[1]
    assert (run / "last.pt").exists()


def test_target_follows_context_with_ema():
    model = GraphJEPA({"File": 4}, [("File", "imports", "File")], hidden=8, layers=1)
    with torch.no_grad():
        for p in model.context.parameters():
            p.add_(1.0)
    before = [p.clone() for p in model.target.parameters()]
    model.update_target(0.5)
    after = list(model.target.parameters())
    ctx = list(model.context.parameters())
    assert all(torch.allclose(a, 0.5 * b + 0.5 * c) for a, b, c in zip(after, before, ctx))

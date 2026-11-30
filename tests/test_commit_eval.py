"""Tests de l'évaluation JEPA de contexte vs PatchCore (étape 8b-éval)."""

import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from scan_jepa.commit_eval import (  # noqa: E402
    build_injected, jepa_scores, merge_rows, score_columns,
)
from scan_jepa.commit_jepa import CommitJEPA, CommitSet  # noqa: E402
from scan_jepa.inject import build_cases  # noqa: E402
from scan_jepa.triage_eval import score_injected  # noqa: E402

from test_commit_dataset import FakeEmbedder  # noqa: E402
from test_inject import MINI_REPO  # noqa: E402


@pytest.fixture(scope="module")
def injected(tmp_path_factory):
    out = tmp_path_factory.mktemp("inj")
    build_cases(MINI_REPO, out, sites_per_template=1)
    ds = tmp_path_factory.mktemp("inj_ds")
    stats = build_injected(out, ds, FakeEmbedder())
    return out, ds, stats


def test_injected_cases_become_samples(injected):
    out, ds, stats = injected
    cset = CommitSet(ds)
    assert len(cset) > 0
    smp = cset.sample(cset.items[0])[1]
    assert {"case", "template", "malicious"} <= set(smp)
    a, b = smp["win_slice"]
    assert b > a and len(smp["win_scale"]) == b - a


def test_jepa_and_patchcore_rows_merge_by_case(injected):
    out, ds, _ = injected
    torch.manual_seed(0)
    model = CommitJEPA(hidden=32, gnn_layers=1, pred_layers=1, hypotheses=2)
    js = jepa_scores(model, CommitSet(ds), 4096, torch.device("cpu"))
    pc = score_injected(out, FakeEmbedder(), device=torch.device("cpu"))
    rows = merge_rows(pc, js, "case")
    assert rows and all(len(r["jepa"]) == len(r["jlocal"]) > 0 for r in rows)
    # Pas de collision entre cas au nom long (les noms ne sont pas tronqués)
    assert len({r["case"] for r in rows}) == len(rows)
    assert all(0 <= d <= 2 for r in rows for d in r["jepa"])


def test_score_columns_rank_by_size():
    rng = random.Random(0)

    def row(i, repo="r"):
        d = [rng.random() for _ in range(3)]
        return {"repo": repo, "date": str(i), "n_windows": 3, "docs_only": False,
                "pc": d, "jepa": d[::-1], "jlocal": d, "malicious": i % 2 == 0}
    calib = [row(i) for i in range(50)]
    evals = [row(i) for i in range(50, 60)]
    inj = [row(i) for i in range(10)]
    score_columns(calib, evals, inj)
    for r in evals + inj:
        for c in ("pc_raw", "pc_size", "jepa_size", "jlocal_size", "combo_size"):
            assert c in r
        assert 0 <= r["pc_size"] <= 1
        assert r["combo_size"] == max(r["pc_size"], r["jepa_size"])


def test_intent_channel_and_swap(injected, tmp_path):
    """Modèle à intention : canal jint présent ; message échangé ≠ le sien."""
    from scan_jepa.commit_dataset import build_repo
    from scan_jepa.commit_eval import message_pool
    from test_commit_dataset import _commit, _git  # noqa: F401
    from scan_jepa.history import build_history

    r = tmp_path / "toy"
    r.mkdir()
    _git(r, "init", "-q")
    _commit(r, {"m.py": "def f(x):\n    return x\n"}, "initial import")
    _commit(r, {"m.py": "def f(x):\n    y = x * 2\n    return y\n"}, "Double the value in f")
    _commit(r, {"m.py": "def f(x):\n    y = x * 2\n    print(y)\n    return y\n"},
            "Print the doubled value")
    build_history(r, tmp_path / "hist", n=10, mode="no-merges", snapshot_every=1)
    build_repo(tmp_path / "hist" / "toy", tmp_path / "ds" / "toy", FakeEmbedder())
    cset = CommitSet(tmp_path / "ds")
    torch.manual_seed(0)
    model = CommitJEPA(hidden=32, gnn_layers=1, pred_layers=1, hypotheses=2, intent=True)
    with torch.no_grad():
        model.no_intent.normal_()
    cpu = torch.device("cpu")
    own = jepa_scores(model, cset, 4096, cpu)
    swapped = jepa_scores(model, cset, 4096, cpu, swap=True)
    assert all("jint" in v for v in own.values())
    assert any(own[k]["jint"] != swapped[k]["jint"] for k in own)
    pool = message_pool(cset)
    assert sum(len(v) for v in pool.values()) == len(cset)
    _, ds, _ = injected
    inj = jepa_scores(model, CommitSet(ds), 4096, cpu, pool={"mini_repo": pool["toy"]})
    assert all("jint" in v for v in inj.values())

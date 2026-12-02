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
    from scan_jepa.commit_eval import attacker_candidates, file_message_pool
    idx = file_message_pool(cset, tmp_path / "hist")
    assert idx["file"][("toy", "m.py")]  # messages indexés par fichier réel
    assert attacker_candidates(idx, "toy", ["m.py"])[0] == "file"
    _, ds, _ = injected
    inj = jepa_scores(model, CommitSet(ds), 4096, cpu, pool={"mini_repo": pool["toy"]})
    assert all("jint" in v for v in inj.values())


def test_attacker_candidates_cascade():
    from scan_jepa.commit_eval import _kind, attacker_candidates
    a, b, c = torch.zeros(3), torch.ones(3), torch.full((3,), 2.0)
    idx = {"file": {("r", "src/x.c"): [a]}, "dir": {("r", "src"): [a, b]},
           "kind": {("r", "ci"): [c]}, "repo": {"r": [a, b, c]}}
    assert attacker_candidates(idx, "r", ["src/x.c"]) == ("file", [a])
    assert attacker_candidates(idx, "r", ["src/y.c"])[0] == "dir"
    assert attacker_candidates(idx, "r", [".github/workflows/t.yml"]) == ("kind", [c])
    assert attacker_candidates(idx, "r", ["doc/z.md"])[0] == "repo"
    assert _kind(".github/workflows/t.yml") == "ci" and _kind("Makefile") == "build"
    assert _kind("a/b.py") == "py"


def test_adaptive_attacker_never_more_suspicious(injected):
    """Avec plusieurs essais, l'attaquant garde le message au jint le plus bas."""
    _, ds, _ = injected
    torch.manual_seed(0)
    model = CommitJEPA(hidden=32, gnn_layers=1, pred_layers=1, hypotheses=2, intent=True)
    cset = CommitSet(ds)
    g = torch.Generator().manual_seed(0)
    msgs = [torch.randn(768, generator=g) for _ in range(4)]
    cpu = torch.device("cpu")
    one = jepa_scores(model, cset, 4096, cpu, candidates=lambda it: msgs)
    best = jepa_scores(model, cset, 4096, cpu, candidates=lambda it: msgs, adaptive=4)
    assert one.keys() == best.keys()
    assert all(sum(best[k]["jint"]) <= sum(one[k]["jint"]) + 1e-6 for k in one)


def test_fisher_and_mean_channel():
    from scan_jepa.commit_eval import add_mean_channel, fisher
    assert fisher(0.0, 0.0) == 0.0
    assert fisher(0.9, 0.9) > fisher(0.99, 0.0) > fisher(0.5, 0.5)
    rows = [{"jint": [0.1, 0.3]}, {"pc": [1.0]}]
    add_mean_channel(rows)
    assert rows[0]["jintm"] == [0.2] and "jintm" not in rows[1]


def test_bootstrap_fp_paired():
    from scan_jepa.commit_eval import bootstrap_fp
    rng = random.Random(1)
    ev = [{"a": rng.random(), "b": 0.0} for _ in range(100)]
    for r in ev:
        r["pc_raw"] = r["a"]
    inj = [{"malicious": True, "a": 0.5 + rng.random() / 2, "b": 1.0,
            "pc_raw": 0.0} for _ in range(50)]
    for r in inj:
        r["pc_raw"] = r["a"]
    out = bootstrap_fp(ev, inj, ["a", "b"], n=200)
    assert out["a"]["diff_ic95"] == [0.0, 0.0]  # même score que la référence
    assert out["b"]["fp"] == 0.0 and out["b"]["diff_ic95"][1] < 0
    lo, hi = out["a"]["ic95"]
    assert lo <= out["a"]["fp"] <= hi


def test_ensemble_of_copies_equals_single(injected):
    from scan_jepa.commit_eval import Ensemble
    _, ds, _ = injected
    torch.manual_seed(0)
    model = CommitJEPA(hidden=32, gnn_layers=1, pred_layers=1, hypotheses=2, intent=True)
    cset, cpu = CommitSet(ds), torch.device("cpu")
    g = torch.Generator().manual_seed(0)
    msgs = [torch.randn(768, generator=g) for _ in range(3)]
    one = jepa_scores(model, cset, 4096, cpu, candidates=lambda it: msgs, adaptive=2)
    ens = Ensemble([model, model])
    assert ens.intent
    two = jepa_scores(ens, cset, 4096, cpu, candidates=lambda it: msgs, adaptive=2)
    assert one.keys() == two.keys()
    for k in one:
        for c in ("jepa", "jint", "jnm"):
            assert one[k][c] == pytest.approx(two[k][c], abs=1e-4)

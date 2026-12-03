"""Tests des utilitaires statistiques de sad_eval (rangs, bootstrap apparié)."""

from scan_jepa.sad_eval import bootstrap_auc, to_ranks


def test_to_ranks_ordre_et_bornes():
    r = to_ranks([10.0, -3.0, 5.0])
    assert r == [1.0, 0.0, 0.5]


def test_bootstrap_auc_separation_parfaite_et_reference():
    pos = {"ref": [1.0, 2.0, 3.0], "bon": [10.0, 11.0, 12.0]}
    neg = {"ref": [1.5, 2.5, 0.5], "bon": [0.0, 1.0, 2.0]}
    ci = bootstrap_auc(pos, neg, ref="ref", n=200)
    a, lo, hi, dlo, dhi = ci["bon"]
    assert a == 1.0 and lo == 1.0 and hi == 1.0
    # La référence contre elle-même : écart nul
    assert ci["ref"][3] == 0.0 and ci["ref"][4] == 0.0
    assert dlo >= 0 and dhi > 0  # « bon » ne perd jamais contre la référence

"""Tests de l'injection de backdoors synthétiques (étape 7)."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from scan_jepa.inject import (  # noqa: E402
    BY_NAME, TEMPLATES, WorkCopy, Edit, apply_function, build_cases, xz_asset,
)

MINI_REPO = Path(__file__).parent / "fixtures" / "mini_repo"


def _tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    out = tmp_path_factory.mktemp("injected")
    before = _tree_hash(MINI_REPO)
    metas = build_cases(MINI_REPO, out, sites_per_template=2)
    assert _tree_hash(MINI_REPO) == before, "le dépôt source a été modifié"
    return out, metas


def test_every_template_family_produces_cases(cases):
    _, metas = cases
    produced = {m["template"] for m in metas}
    # Le mini-dépôt a du Python, Rust, C/C++, shell, un Makefile et un workflow
    assert produced == {t.name for t in TEMPLATES}


def test_function_injection_touches_the_target_function(cases):
    _, metas = cases
    for m in metas:
        if m["target"] == "function":
            assert m["site"] in m["changed"].get("Function", []), m


def test_new_function_and_asset_appear_as_new_nodes(cases):
    _, metas = cases
    newfn = [m for m in metas if m["template"] == "newfn_mal"]
    assert any(any(n.endswith(("update_check", "_update_check")) for n in m["changed"]["Function"])
               for m in newfn)
    xz = [m for m in metas if m["template"] == "xz_mal"]
    assert xz and all(any(n.endswith(".xz") for n in m["changed"].get("Asset", [])) for m in xz)


def test_case_files_are_saved(cases):
    out, metas = cases
    repo = MINI_REPO.name
    saved = json.loads((out / repo / "cases.json").read_text(encoding="utf-8"))
    assert len(saved) == len(metas)
    first = torch.load(out / repo / f"{saved[0]['case']}.pt", weights_only=False)
    assert set(first) == {"data", "changed", "texts"}
    # Le texte « après » d'une injection dans une fonction contient la charge
    fn = next(m for m in saved if m["template"] == "fn_exec")
    case = torch.load(out / repo / f"{fn['case']}.pt", weights_only=False)
    before, after = case["texts"][fn["site"]]
    assert "203.0.113.7" in after and "203.0.113.7" not in before
    assert not (out / "_work" / repo).exists()  # copie de travail supprimée


def test_python_injection_goes_after_docstring(tmp_path):
    src = 'def f(x):\n    """Doc."""\n    return x\n'
    (tmp_path / "m.py").write_text(src, encoding="utf-8")
    node = {"file": "m.py", "language": "python", "lineno": 1, "end_lineno": 3}
    edits = apply_function(tmp_path, BY_NAME["fn_log"], node)
    text = edits[0].content.decode()
    assert text.splitlines()[2] == "    print('debug: entering function')"
    compile(text, "m.py", "exec")  # toujours du Python valide (compilé, jamais exécuté)


def test_workcopy_restores_exactly(tmp_path):
    src = tmp_path / "src"
    (src / "a").mkdir(parents=True)
    (src / "a" / "f.txt").write_bytes(b"x\r\ny")
    work = WorkCopy(src, tmp_path / "work")
    work.apply([Edit("a/f.txt", b"changed"), Edit("new/dir/g.bin", b"\x00")])
    work.restore()
    assert (work.root / "a" / "f.txt").read_bytes() == b"x\r\ny"
    assert not (work.root / "new").exists()


def test_xz_asset_is_high_entropy():
    from scan_jepa.files import shannon_entropy
    data = xz_asset(1)
    assert data.startswith(b"\xfd7zXZ\x00") and shannon_entropy(data) > 7.5


def test_evaluate_end_to_end(cases, tmp_path):
    """Évaluation complète avec un petit modèle non entraîné : un score fini par
    cas, un rang dans [0, 1], et le résumé contient les trois scoreurs."""
    from scan_jepa.evaluate import evaluate
    from scan_jepa.features import NODE_TYPES, feature_dim
    from scan_jepa.jepa import GraphJEPA
    out, metas = cases
    clean = torch.load(out / MINI_REPO.name / "clean.pt", weights_only=False)
    config = {"edge_types": [list(e) for e in clean.edge_types], "hidden": 16, "layers": 1}
    model = GraphJEPA({t: feature_dim(t) for t in NODE_TYPES},
                      [tuple(e) for e in config["edge_types"]], 16, 1)
    torch.save({"model": model.state_dict(), "config": config}, tmp_path / "m.pt")
    summary = evaluate(out, tmp_path / "m.pt", tmp_path / "eval", torch.device("cpu"))
    assert set(summary["all"]) >= {"jepa", "random", "featdist"}
    rows = (tmp_path / "eval" / "cases.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == len(metas) + 1 and "nan" not in "".join(rows)


def test_delta_score_is_zero_without_change(cases):
    """Même graphe avant/après : le surcroît de surprise doit être nul."""
    from scan_jepa.evaluate import jepa_delta_score, reference_stats
    from scan_jepa.features import NODE_TYPES, feature_dim
    from scan_jepa.jepa import GraphJEPA
    from scan_jepa.train import GraphItem
    out, _ = cases
    clean = torch.load(out / MINI_REPO.name / "clean.pt", weights_only=False)
    model = GraphJEPA({t: feature_dim(t) for t in NODE_TYPES}, list(clean.edge_types),
                      16, 1).eval()
    g = GraphItem(clean, torch.device("cpu"))
    changed = {"Function": [0, 3, 5], "File": [2]}
    stats = reference_stats(model, g, rounds=2)
    assert abs(jepa_delta_score(model, g, clean, g, clean, changed, stats)) < 1e-5


def test_sensitivity_hash_scores(cases):
    """Une injection dans une fonction déplace sa représentation (distance > 0),
    et le résumé couvre les groupes attendus."""
    from scan_jepa.sensitivity import HashRepr, case_scores, summarize
    out, _ = cases
    rows = case_scores(out, [HashRepr()])
    fn = [r for r in rows if r["template"] == "fn_exec"]
    assert fn and all(r["hash"] > 0 for r in fn)
    summary = summarize(rows, ["hash"])
    assert {"all", "function", "build_ci", "xz"} <= set(summary)


def test_injection_never_executes_anything(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("exécution interdite pendant l'injection")
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(os, "system", boom)
    build_cases(MINI_REPO, tmp_path, sites_per_template=1,
                templates=[BY_NAME["fn_exec"], BY_NAME["xz_mal"], BY_NAME["make_mal"]])

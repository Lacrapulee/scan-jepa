"""Tests de l'étape 5 : rejeu de l'historique Git (lecture seule)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
if shutil.which("git") is None:
    pytest.skip("git absent", allow_module_level=True)

from scan_jepa.history import TreeMirror, build_history, list_commits  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                           "-c", "core.autocrlf=false", *args],
                          capture_output=True, check=True, text=True).stdout


def _commit(repo: Path, files: dict, msg: str) -> None:
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", msg)


@pytest.fixture()
def repo(tmp_path):
    r = tmp_path / "toy"
    r.mkdir()
    _git(r, "init", "-q")
    _commit(r, {"m.py": "def f(x):\n    y = x + 1\n    return y\n"}, "initial")
    _commit(r, {"m.py": "def f(x):\n    y = x + 1\n    print(y)\n    return y\n"},
            "Log the value")
    _commit(r, {"n.py": "def g():\n    a = 1\n    b = 2\n    return a + b\n"}, "Add g")
    # Pièges posés APRÈS les commits : ils écriraient un témoin s'ils s'exécutaient
    witness = tmp_path / "PWNED"
    hook = f"#!/bin/sh\necho hook > '{witness.as_posix()}'\n"
    for name in ("post-checkout", "reference-transaction", "pre-auto-gc", "post-index-change"):
        (r / ".git" / "hooks" / name).write_text(hook, encoding="utf-8", newline="\n")
    (r / ".gitattributes").write_text("*.py filter=evil diff=evil\n", encoding="utf-8")
    _git(r, "config", "filter.evil.smudge", f"sh -c 'echo smudge > {witness.as_posix()}; cat'")
    _git(r, "config", "diff.evil.textconv", f"sh -c 'echo textconv > {witness.as_posix()}'")
    return r


def test_list_commits_oldest_first(repo):
    commits = list_commits(repo, 10)
    assert [c.message for c in commits] == ["Log the value", "Add g"]  # le 1er n'a pas de parent
    assert all(len(c.sha) == 40 for c in commits)


def test_history_records_changed_nodes_and_texts(repo, tmp_path):
    out = tmp_path / "hist"
    recs = build_history(repo, out, n=10)
    assert len(recs) == 2
    first, second = recs
    assert first["message"] == "Log the value"
    assert [tuple(f) for f in first["files"]] == [("M", "m.py")]
    before, after = first["texts"]["m.py::f"]
    assert "print(y)" in after and "print(y)" not in before
    assert "n.py::g" in second["changed"]["Function"]
    assert second["texts"]["n.py::g"][0] is None  # nouvelle fonction : pas d'« avant »
    lines = (out / "toy" / "commits.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["sha"] == first["sha"]
    assert "author" not in lines[0] and "t@t" not in "".join(lines)  # pas d'e-mail
    assert not (out / "_work" / "toy").exists()


def test_snapshots_give_parent_structure(repo, tmp_path):
    import torch
    recs = build_history(repo, tmp_path / "hist", n=10, snapshot_every=1)
    for r in recs:
        snap = torch.load(tmp_path / "hist" / "toy" / "snapshots" / f"{r['snapshot']}.pt",
                          weights_only=False)
        assert r["snapshot"] == r["parent"]
        # La fonction g n'existe pas encore dans le parent du commit « Add g »
        if r["message"] == "Add g":
            assert "n.py::g" not in snap["Function"].node_ids
    recs = build_history(repo, tmp_path / "h2", n=10, snapshot_every=5)
    assert {r["snapshot"] for r in recs} == {recs[0]["parent"]}


def test_history_never_runs_hooks_or_filters(repo, tmp_path):
    build_history(repo, tmp_path / "hist", n=10)
    assert not (tmp_path / "PWNED").exists()


def test_triage_scores_real_commits(repo, tmp_path):
    import torch

    from scan_jepa.sensitivity import HashRepr
    from scan_jepa.triage_eval import report, score_history, thresholds
    build_history(repo, tmp_path / "hist", n=10)
    rows = score_history(tmp_path / "hist", HashRepr(), device=torch.device("cpu"))
    assert len(rows) == 2
    # Commit « Log the value » : une seule ligne ajoutée, print(y)
    assert rows[0]["n_windows"] == 1 and 0 < rows[0]["dists"][0] <= 1
    injected = [{"malicious": True, "raw": v} for v in (0.9, 0.8, 0.7, 0.6, 0.5)] + \
               [{"malicious": False, "raw": 0.1}]
    assert thresholds(injected, "raw", (0.8,))[0.8] == 0.6  # 4 sur 5 attrapés
    for r in rows:
        r["raw"] = 0.65
    rep = report(rows, injected, cols=("raw",))
    assert rep["groups"]["tous"]["raw@80"] == 1.0
    assert rep["groups"]["anodins injectés"]["raw@80"] == 0.0


def test_calibration_penalizes_size():
    """À nouveauté maximale égale, un commit qui touche plus de lignes est
    moins suspect (son max élevé est attendu par le seul effet du nombre)."""
    from scan_jepa.triage_eval import calibrated
    null = sorted([i / 100 for i in range(100)])
    small = calibrated([0.95], null)
    big = calibrated([0.95] + [0.1] * 99, null)
    assert small > big > 0
    assert calibrated([0.999], null) > small  # plus nouveau → plus suspect


def test_size_calibration_compares_to_same_size_commits():
    from scan_jepa.triage_eval import add_scores, size_bucket, size_nulls
    assert [size_bucket(n) for n in (1, 2, 3, 4, 7, 8)] == [0, 1, 1, 2, 2, 3]
    # Commits sains : les petits ont un max bas, les gros un max haut
    calib = [{"repo": "r", "n_windows": 1, "dists": [0.1 + i / 1000]} for i in range(40)] + \
            [{"repo": "r", "n_windows": 200, "dists": [0.6 + i / 1000] * 200} for i in range(40)]
    snulls = size_nulls(calib)
    rows = [{"repo": "r", "n_windows": 1, "dists": [0.5]},
            {"repo": "r", "n_windows": 200, "dists": [0.5] * 200}]
    add_scores(rows, {}, snulls)
    assert rows[0]["size"] == 1.0 and rows[1]["size"] == 0.0  # même brut, verdicts opposés


def test_doc_lines_are_not_code_windows():
    from scan_jepa.triage_eval import touched
    texts = {"README.md": ["Intro", "Intro\nNew paragraph"],
             "m.py::f": ["a = 1", "a = 1\nos.system(x)"]}
    assert touched(texts) == ["os.system(x)"]


def test_no_merges_mode_decomposes_branches(repo, tmp_path):
    _git(repo, "checkout", "-q", "-b", "feature", "HEAD~1")
    _commit(repo, {"m.py": "def f(x):\n    y = x + 2\n    print(y)\n    return y\n"},
            "Feature tweak")
    _git(repo, "checkout", "-q", "-")
    _git(repo, "merge", "-q", "--no-ff", "--no-edit", "feature")
    msgs = [c.message for c in list_commits(repo, 10, mode="no-merges")]
    assert "Feature tweak" in msgs and not any(m.startswith("Merge") for m in msgs)
    recs = build_history(repo, tmp_path / "nm", n=10, mode="no-merges")
    tweak = next(r for r in recs if r["message"] == "Feature tweak")
    # Comparé à SON parent (branche), pas à la branche principale
    before, after = tweak["texts"]["m.py::f"]
    assert "x + 1" in before and "x + 2" in after
    from scan_jepa.history import load_text_store
    store = load_text_store(tmp_path / "nm" / "toy")
    assert store[tweak["parent_texts"]["m.py::f"]] == before


def test_mirror_reflects_tree_without_checkout(repo, tmp_path):
    commits = list_commits(repo, 10)
    mirror = TreeMirror(repo, tmp_path / "mirror")
    try:
        mirror.sync(commits[0].parents[0])
        assert sorted(p.name for p in mirror.root.iterdir()) == ["m.py"]
        changes = mirror.sync(commits[-1].sha)
        assert ("A", "n.py") in changes and ("M", "m.py") in changes
        assert (mirror.root / "m.py").read_text(encoding="utf-8").count("print(y)") == 1
    finally:
        mirror.close()
    # Le dépôt lui-même n'a pas bougé (toujours sur HEAD, fichiers intacts)
    assert _git(repo, "status", "--porcelain").strip() in ("", "?? .gitattributes")


def test_list_commits_until_stops_before_head(repo):
    """--until : rejouer l'historique tel qu'il était avant un incident."""
    every = list_commits(repo, 10)
    before = list_commits(repo, 10, until=every[-2].sha)
    assert [c.sha for c in before] == [c.sha for c in every[:-1]]


def test_build_history_on_explicit_shas(repo, tmp_path):
    """--shas-file : rejouer des commits précis, non consécutifs."""
    from scan_jepa.history import commits_from_shas
    every = list_commits(repo, 10)
    pick = [every[-1].sha, every[0].sha]
    got = commits_from_shas(repo, pick)
    assert {c.sha for c in got} == set(pick)
    assert [c.date for c in got] == sorted(c.date for c in got)  # du plus ancien au plus récent
    recs = build_history(repo, tmp_path / "h", shas=pick)
    assert [r["sha"] for r in recs] == [c.sha for c in got]
    assert all(r["parent"] == c.parents[0] for r, c in zip(recs, got))


def test_mirror_exclude_patterns(repo, tmp_path):
    every = list_commits(repo, 10)
    m = TreeMirror(repo, tmp_path / "m", exclude=("n.*",))
    files = [p for _, p in m.sync(every[-1].sha)]
    m.close()
    assert "m.py" in files and "n.py" not in files


def test_mirror_handles_file_becoming_directory(tmp_path):
    """Bug curl : .github/ISSUE_TEMPLATE passe de fichier à dossier."""
    r = tmp_path / "fd"
    r.mkdir()
    _git(r, "init", "-q")
    _commit(r, {"m.py": "x = 1\n", "T": "un fichier\n"}, "initial")
    (r / "T").unlink()
    _commit(r, {"T/a.md": "un dossier\n"}, "file to dir")
    import shutil as _sh
    _sh.rmtree(r / "T")
    _commit(r, {"T": "de nouveau un fichier\n"}, "dir to file")
    commits = list_commits(r, 10)
    m = TreeMirror(r, tmp_path / "m")
    for c in [commits[0].parents[0]] + [c.sha for c in commits]:
        m.sync(c)
    assert (tmp_path / "m" / "T").is_file()
    m.sync(commits[0].sha)
    assert (tmp_path / "m" / "T" / "a.md").is_file()
    m.close()

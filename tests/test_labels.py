"""Tests des étiquettes semi-supervisées (VIC, témoins, vraies backdoors)."""

import json

from scan_jepa.history import list_commits
from scan_jepa.labels import REAL_BACKDOORS, controls, curl_vics

from test_history import repo  # noqa: F401  (fixture)


def test_curl_vics_parses_osv_git_ranges(tmp_path):
    data = [{"id": "CURL-CVE-1", "summary": "s", "database_specific": {"CWE": {"id": "CWE-1"}},
             "affected": [{"ranges": [
                 {"type": "SEMVER", "events": [{"introduced": "7.1"}]},
                 {"type": "GIT", "events": [{"introduced": "a" * 40}, {"fixed": "b" * 40}]}]}]},
            {"id": "CURL-CVE-2", "affected": [{"ranges": [
                {"type": "GIT", "events": [{"introduced": "a" * 40}]}]}]}]
    f = tmp_path / "v.json"
    f.write_text(json.dumps(data))
    v = curl_vics(f)
    assert len(v) == 1 and v[0]["sha"] == "a" * 40 and v[0]["cwe"] == "CWE-1"


def test_controls_are_other_commits_nearby(repo):  # noqa: F811
    every = list_commits(repo, 10)
    pos = [every[-1].sha]
    ctrl = controls(repo, pos, per=2)
    assert pos[0] in ctrl and pos[0] not in ctrl[pos[0]]
    assert 1 <= len(ctrl[pos[0]]) <= 2


def test_real_backdoors_are_full_shas():
    assert all(len(s) == 40 for shas in REAL_BACKDOORS.values() for s in shas)


def test_osv_vics_filtre_le_depot_et_dedoublonne(tmp_path):
    import json
    import zipfile

    from scan_jepa.labels import osv_vics
    def entry(i, repo, sha):
        return {"id": f"OSV-{i}", "summary": "crash", "affected": [{"ranges": [
            {"type": "GIT", "repo": repo, "events": [{"introduced": sha}, {"fixed": "f" * 40}]}]}]}
    z = tmp_path / "all.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("a.json", json.dumps(entry(1, "https://github.com/x/y.git", "a" * 40)))
        zf.writestr("b.json", json.dumps(entry(2, "https://github.com/x/y/", "a" * 40)))
        zf.writestr("c.json", json.dumps(entry(3, "https://github.com/x/z", "b" * 40)))
        zf.writestr("d.json", json.dumps(entry(4, "https://github.com/x/y", "0")))
    out = osv_vics(z, "https://github.com/X/Y")
    assert [v["sha"] for v in out] == ["a" * 40]

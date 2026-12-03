"""Tests de l'étape 10 (baselines Semgrep / pouvoirs) — sans lancer Semgrep."""

from scan_jepa.semgrep_eval import (added_lines, capability_score, finding_key, fragment_text,
                                    fragments, recall_at_budget, select_rules)


def test_fragment_text_retire_les_entetes_synthetiques():
    # Nœud File non-code : 1re ligne = tokens du chemin
    assert fragment_text("CMakeLists.txt", "CMakeLists txt\nproject(x)\n") == "project(x)\n"
    # BuildStep Makefile : 1re ligne = cible
    assert fragment_text("Makefile::all", "all \nall:\n\tcc x.c\n") == "all:\n\tcc x.c\n"
    # Fonction C : inchangée ; méthode Python : dé-indentée
    assert fragment_text("a.c::f", "int f(){}\n") == "int f(){}\n"
    assert fragment_text("m.py::A.f", "    def f(self):\n        pass\n").startswith("def f")
    assert fragment_text("a.c::f", None) == ""


def test_fragments_ignore_la_doc():
    frags = fragments({"README.md": ["README md\na", "README md\nb"],
                       "src/x.c::f": [None, "void f(){}"]})
    assert [f[0] for f in frags] == ["src/x.c::f"]
    assert frags[0][2] == "" and frags[0][3] == "void f(){}"


def test_added_lines_et_pouvoirs_nouveaux_seulement():
    frags = [("a.c::f", "a.c", "x = 1;\nsystem(cmd);", "x = 1;\nsystem(cmd);\n"
              "char *h = getenv(\"HTTP_USER_AGENTT\");\neval(h);")]
    lines = added_lines(frags)
    assert "x = 1;" not in lines and "system(cmd);" not in lines  # déjà présent avant
    score, cats = capability_score(lines)
    assert cats == ["env_input", "eval"]
    assert 2 <= score < 3


def test_pas_de_pouvoir_sur_du_code_banal():
    assert capability_score(["int n = len + 1;", "return n;"]) == (0.0, [])


def test_finding_key_independante_de_la_position():
    r1 = {"check_id": "python.lang.eval-detected", "extra": {"lines": "  eval(x)  "}}
    r2 = {"check_id": "python.lang.eval-detected", "extra": {"lines": "eval(x)"}}
    assert finding_key(r1) == finding_key(r2) == ("eval-detected", "eval(x)")


def test_recall_at_budget_egalites_contre_le_detecteur():
    normal = [0.0] * 95 + [1.0] * 5
    # À 5 % : seuil = 1.0, il faut être strictement au-dessus
    assert recall_at_budget(normal, [2.0, 1.0, 0.0], 0.05) == 1 / 3
    # À 20 % : seuil = 0.0, tout score > 0 est détecté
    assert recall_at_budget(normal, [2.0, 1.0, 0.0], 0.20) == 2 / 3


def test_select_rules_ignore_les_fixtures(tmp_path):
    src = tmp_path / "rules" / "python"
    src.mkdir(parents=True)
    (src / "r.yaml").write_text("rules:\n  - id: x\n", encoding="utf-8")
    (src / "r.test.yaml").write_text("rules:\n  - id: y\n", encoding="utf-8")
    (src / "data.yaml").write_text("key: value\n", encoding="utf-8")
    n = select_rules(tmp_path / "rules", tmp_path / "out", dirs=("python",))
    assert n == 1 and (tmp_path / "out" / "python" / "r.yaml").exists()

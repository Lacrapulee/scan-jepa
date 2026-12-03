"""Étape 10 : comparaison à des outils existants (Semgrep, détecteur de « pouvoirs »).

Question : qu'est-ce que le JEPA attrape que des outils classiques ratent, et
inversement ?

Deux baselines, appliquées aux MÊMES fragments que voit le JEPA (fonctions, étapes
de build, fichiers non-code, avant et après chaque commit) :
- Semgrep (règles publiques semgrep-rules, hors ligne, sans télémétrie) : score =
  alertes NOUVELLES (présentes après, absentes avant), pondérées par sévérité ;
- « pouvoirs » (à la Capslock) : expressions régulières sur les lignes AJOUTÉES
  (exécution, eval, réseau, environnement, obfuscation, build...) ; score = nombre de
  catégories de pouvoirs nouvelles.

Analogie image : Semgrep et les pouvoirs sont des détecteurs « à gabarit » (on
cherche des motifs connus) ; le JEPA est un détecteur d'anomalie appris (on cherche
ce qui ne colle pas au contexte).

Sécurité : rien n'est exécuté. Semgrep ne fait que parser les fragments, écrits
depuis les textes déjà extraits par cat-file.

    python -m scan_jepa.semgrep_eval scores     # calcule les scores (long)
    python -m scan_jepa.semgrep_eval compare    # tableaux de comparaison
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap
from collections import Counter
from pathlib import Path

import torch

from .triage_eval import node_is_doc

RULE_DIRS = ("c", "python", "bash", "php", "javascript", "generic", "yaml/github-actions")
SEVERITY = {"ERROR": 3.0, "WARNING": 2.0, "INFO": 1.0}

# Catégories de « pouvoirs » : ce qu'un commit donne de nouveau au code
CAPABILITIES = {
    "exec": r"\b(system|popen|exec[lv]p?e?|posix_spawn|subprocess|os\.system|Command::new"
            r"|spawn|shell_exec|passthru|proc_open)\s*\(|\b(sh|bash)\s+-c\b",
    "eval": r"\b(eval|exec|compile|__import__|dlopen|dlsym|LoadLibrary|GetProcAddress"
            r"|ctypes|create_function|assert)\s*\(",
    "network": r"\b(socket|connect|getaddrinfo|gethostbyname|urlopen|TcpStream|reqwest"
               r"|requests\.(get|post)|urllib|fsockopen)\b|\b(curl|wget)\s+|https?://",
    "env_input": r"\b(getenv|secure_getenv|environ|env::var|\$_(SERVER|GET|POST|COOKIE"
                 r"|REQUEST)|HTTP_[A-Z_]+|getpwnam|getuid)\b",
    "obfuscation": r"\b(base64|b64decode|unhexlify|fromhex|xxd|uudecode)\b|(\\x[0-9a-fA-F]{2}){4,}"
                   r"|\btr\s+['\"]?[\\a-z\-]+['\"]?\s+['\"]?[\\a-z\-]+|\bhead\s+-c\b|\bdd\s+if=",
    "build_hook": r"\b(add_custom_command|execute_process|check_c_source_compiles|try_compile"
                  r"|AC_TRY_|AC_RUN_IFELSE|LD_PRELOAD|ifunc|__attribute__\s*\(\(\s*constructor"
                  r"|postinstall|preinstall|build\.rs)\b",
    "fs_sensitive": r"(/etc/(passwd|shadow|sudoers)|authorized_keys|\.ssh/|/tmp/|chmod\s+[0-7]*7"
                    r"|\bchmod\s*\(|\bsetuid\b|\bunlink\s*\()",
    "auth_crypto": r"\b(password|passwd|RSA_public_decrypt|EVP_|verify_?signature|check_?auth"
                   r"|strcmp\s*\(\s*\w*(key|pass|token))",
}
CAP_RE = {k: re.compile(v, re.IGNORECASE) for k, v in CAPABILITIES.items()}


# ---------------------------------------------------------------------------
# Fragments (mêmes nœuds que le JEPA)
# ---------------------------------------------------------------------------

def fragment_path(node: str) -> str | None:
    """Chemin de fichier d'un nœud (fonction `a/b.c::f` → `a/b.c`) ; None si ignoré."""
    path = node.split("::", 1)[0]
    return None if not path or node_is_doc(node) else path


def fragment_text(node: str, text: str | None) -> str:
    """Retire l'en-tête ajouté par features._content_text (tokens du chemin ou cible de
    build) pour rendre un fragment analysable ; dé-indente le Python."""
    if not text:
        return ""
    path = node.split("::", 1)[0]
    if "::" not in node or is_build_path(path):
        # Nœud File ou BuildStep : la 1re ligne est un en-tête synthétique
        text = text.split("\n", 1)[1] if "\n" in text else ""
    elif path.endswith(".py"):
        text = textwrap.dedent(text)
    return text


def is_build_path(path: str) -> bool:
    """Fichiers dont les nœuds `chemin::x` sont des BuildStep (pas des fonctions)."""
    name = path.rsplit("/", 1)[-1]
    return name.startswith(("Makefile", "GNUmakefile", "makefile")) or \
        name.endswith((".mk", ".yml", ".yaml")) or name == "Cargo.toml"


def fragments(texts: dict) -> list[tuple[str, str, str, str]]:
    """[(nœud, chemin, avant, après)] pour les nœuds analysables d'un commit."""
    out = []
    for node, pair in texts.items():
        before, after = (pair + [None, None])[:2] if isinstance(pair, list) else pair
        path = fragment_path(node)
        if path is None:
            continue
        out.append((node, path, fragment_text(node, before), fragment_text(node, after)))
    return out


def added_lines(frags) -> list[str]:
    """Lignes ajoutées (multiensemble après − avant), sans les blancs."""
    before = Counter(ln.strip() for _, _, b, _ in frags for ln in b.splitlines())
    after = Counter(ln.strip() for _, _, _, a in frags for ln in a.splitlines())
    return [ln for ln, n in (after - before).items() for _ in range(n) if ln]


def capability_score(lines: list[str]) -> tuple[float, list[str]]:
    """Catégories de pouvoirs présentes dans les lignes ajoutées.

    Score = nombre de catégories + 0,01 × lignes concernées (départage)."""
    cats, hits = set(), 0
    for ln in lines:
        found = [k for k, rx in CAP_RE.items() if rx.search(ln)]
        cats.update(found)
        hits += bool(found)
    return len(cats) + 0.01 * hits, sorted(cats)


# ---------------------------------------------------------------------------
# Semgrep
# ---------------------------------------------------------------------------

def select_rules(rules_root: Path, dest: Path, dirs=RULE_DIRS) -> int:
    """Copie les fichiers de règles (pas les fixtures de test) dans `dest`."""
    if dest.exists():
        shutil.rmtree(dest)
    n = 0
    for d in dirs:
        for f in (rules_root / d).rglob("*.yaml"):
            if f.name.endswith((".test.yaml", ".fixed.yaml")):
                continue
            head = f.read_text(encoding="utf-8", errors="replace")[:2000]
            if not re.search(r"^rules\s*:", head, re.MULTILINE):
                continue
            out = dest / f.relative_to(rules_root)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out)
            n += 1
    return n


def finding_key(r: dict) -> tuple[str, str]:
    """Alerte indépendante de la position : (règle, ligne visée normalisée)."""
    line = " ".join(r.get("extra", {}).get("lines", "").split())
    return r["check_id"].rsplit(".", 1)[-1], line


def run_semgrep(target: Path, rules: Path, out_json: Path, semgrep: str) -> list[dict]:
    env = dict(os.environ, SEMGREP_ENABLE_VERSION_CHECK="0", SEMGREP_SEND_METRICS="off",
               PYTHONUTF8="1")
    cmd = [semgrep, "scan", "--metrics=off", "--disable-version-check", "--config", str(rules),
           "--json", "-o", str(out_json), "-q", "--no-git-ignore", "--timeout", "10",
           "--max-target-bytes", "2000000", "-j", "6", str(target)]
    subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not out_json.exists():
        return []
    return json.loads(out_json.read_text(encoding="utf-8"))["results"]


def score_units(units: list[tuple[dict, list]], work: Path, rules: Path,
                semgrep: str) -> list[dict]:
    """units : [(identifiant, fragments)]. Écrit chaque fragment avant/après sous son
    vrai chemin (filtres de chemin des règles), lance Semgrep une fois, puis compte
    les alertes nouvelles par unité."""
    if work.exists():
        shutil.rmtree(work)
    where = {}
    for u, (_, frags) in enumerate(units):
        for f, (node, path, before, after) in enumerate(frags):
            for side, text in (("b", before), ("a", after)):
                if not text:
                    continue
                d = work / f"{u}_{f}_{side}"
                p = d / path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text, encoding="utf-8", errors="replace")
                where[d.name] = (u, side)
    results = run_semgrep(work, rules, work.parent / (work.name + ".json"), semgrep) \
        if where else []
    found = [{"b": Counter(), "a": Counter()} for _ in units]
    sev = {}
    for r in results:
        rel = Path(r["path"]).resolve().relative_to(work.resolve()).parts[0]
        if rel not in where:
            continue
        u, side = where[rel]
        k = finding_key(r)
        found[u][side][k] += 1
        sev[k] = SEVERITY.get(r.get("extra", {}).get("severity", "INFO"), 1.0)
    out = []
    for (ident, frags), f in zip(units, found):
        new = f["a"] - f["b"]
        cap, cats = capability_score(added_lines(frags))
        out.append({**ident, "semgrep": sum(sev[k] * n for k, n in new.items()),
                    "semgrep_rules": sorted({k[0] for k in new}),
                    "caps": cap, "caps_cats": cats})
    shutil.rmtree(work, ignore_errors=True)
    return out


def history_units(history_dir: Path):
    """Par dépôt : [(identifiant, fragments)] de chaque commit avec textes."""
    for repo_dir in sorted(p for p in history_dir.iterdir() if (p / "commits.jsonl").exists()):
        units = []
        with open(repo_dir / "commits.jsonl", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec.get("texts") is None:
                    continue
                units.append(({"repo": repo_dir.name, "sha": rec["sha"][:12],
                               "date": rec["date"]}, fragments(rec["texts"])))
        yield repo_dir.name, units


def injected_units(cases_dir: Path):
    for repo_dir in sorted(p for p in cases_dir.iterdir() if (p / "cases.json").exists()):
        metas = json.loads((repo_dir / "cases.json").read_text(encoding="utf-8"))
        units = []
        for meta in metas:
            case = torch.load(repo_dir / f"{meta['case']}.pt", weights_only=False)
            units.append(({"repo": meta["repo"], "case": meta["case"],
                           "template": meta["template"], "malicious": meta["malicious"]},
                          fragments(case["texts"])))
        yield repo_dir.name, units


def cmd_scores(args) -> int:
    semgrep = shutil.which("semgrep", path=str(Path(sys.executable).parent)) or "semgrep"
    rules = args.out / "rules"
    print("règles :", select_rules(args.rules, rules), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    sets = {"val": ("hist", args.history_val), "real": ("hist", args.history_real),
            "labels": ("hist", args.history_labels), "injected": ("inj", args.injected)}
    for name, (kind, src) in sets.items():
        dest = args.out / f"scores_{name}.json"
        if dest.exists() and not args.force:
            print(f"{name} : déjà calculé", flush=True)
            continue
        rows = []
        gen = history_units(src) if kind == "hist" else injected_units(src)
        for repo, units in gen:
            rows += score_units(units, args.out / "_work", rules, semgrep)
            print(f"{name} {repo} : {len(units)} unités", flush=True)
        dest.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# Comparaison
# ---------------------------------------------------------------------------

def rank_cdf(ref: list[float]):
    """x → -log(1 - rang de x parmi ref) (même échelle « rareté » pour tous les scores)."""
    import bisect
    ref = sorted(ref)

    def f(x):
        lo, hi = bisect.bisect_left(ref, x), bisect.bisect_right(ref, x)
        return -math.log(1 - (lo + 0.5 * (hi - lo)) / (len(ref) + 1))
    return f


def recall_at_budget(normal: list[float], bad: list[float], budget: float) -> float:
    """Part des malveillants STRICTEMENT au-dessus du seuil qui signale `budget` des
    sains (égalités comptées contre le détecteur : un score nul ne détecte rien)."""
    s = sorted(normal, reverse=True)
    k = max(0, math.ceil(budget * len(s)) - 1)
    thr = s[k]
    # si le seuil vaut le minimum possible (tous à 0), rien n'est détecté
    return sum(b > thr for b in bad) / len(bad) if bad else float("nan")


def detected_at(normal: list[float], x: float, budget: float) -> bool:
    s = sorted(normal, reverse=True)
    return x > s[max(0, math.ceil(budget * len(s)) - 1)]


def rank_of(rows: list[dict], col: str, sha: str) -> int | None:
    mine = [r[col] for r in rows if r["sha"].startswith(sha[:12])]
    return sum(r[col] >= mine[0] for r in rows) if mine else None


def cmd_compare(args) -> int:
    from .labels import REAL_BACKDOORS
    from .sad_head import auc
    budgets = (0.01, 0.05, 0.10, 0.20)
    sg = {n: json.loads((args.out / f"scores_{n}.json").read_text(encoding="utf-8"))
          for n in ("val", "real", "labels", "injected")}
    rep = {}

    # --- 1. Synthétique : commits sains récents de validation vs injections malveillantes
    evals = json.loads((args.jepa_run / "commits.json").read_text(encoding="utf-8"))
    inj = json.loads((args.jepa_run / f"injected_{args.attacker}.json")
                     .read_text(encoding="utf-8"))
    s_val = {(r["repo"], r["sha"]): r for r in sg["val"]}
    s_inj = {(r["repo"], r["case"]): r for r in sg["injected"]}
    normal = [dict(r, **{k: s_val[(r["repo"], r["sha"])][k] for k in ("semgrep", "caps")})
              for r in evals if (r["repo"], r["sha"]) in s_val]
    bad = [dict(r, **{k: s_inj[(r["repo"], r["case"])][k]
                      for k in ("semgrep", "caps", "semgrep_rules", "caps_cats")})
           for r in inj if r["malicious"] and (r["repo"], r["case"]) in s_inj]
    cols = ["semgrep", "caps", args.jepa_col]
    # Fusions : rareté calibrée sur les commits sains (aucune étiquette utilisée)
    cdf = {c: rank_cdf([r[c] for r in normal]) for c in cols}
    for r in normal + bad:
        r["fus_semgrep_jepa"] = cdf["semgrep"](r["semgrep"]) + cdf[args.jepa_col](r[args.jepa_col])
        r["fus_tous"] = r["fus_semgrep_jepa"] + cdf["caps"](r["caps"])
    cols += ["fus_semgrep_jepa", "fus_tous"]
    rep["synthétique"] = {
        "n": {"sains": len(normal), "malveillants": len(bad)},
        "rappel": {c: {f"{b:.0%}": recall_at_budget([r[c] for r in normal], [r[c] for r in bad], b)
                       for b in budgets} for c in cols}}
    # Recouvrement au budget de 10 %
    det = {c: [detected_at([r[c] for r in normal], r[c], 0.10) for r in bad]
           for c in ("semgrep", "caps", args.jepa_col)}
    venn = Counter()
    by_template = {}
    for i, r in enumerate(bad):
        sgd, jd = det["semgrep"][i] or det["caps"][i], det[args.jepa_col][i]
        cell = ("outils seuls" if sgd and not jd else "JEPA seul" if jd and not sgd
                else "les deux" if jd else "aucun")
        venn[cell] += 1
        t = by_template.setdefault(r["template"], Counter())
        t[cell] += 1
    rep["synthétique"]["recouvrement@10%"] = dict(venn)
    rep["synthétique"]["par_gabarit"] = {k: dict(v) for k, v in sorted(by_template.items())}

    # --- 2. Vraies attaques : rang parmi les commits récents (mêmes ensembles que real_eval)
    s_real = {r["sha"]: r for r in sg["real"]}
    rep["réel"] = {}
    for repo, run in (("tukaani-project_xz", args.real_xz), ("php_php-src", args.real_php)):
        rows = [r for r in json.loads((run / "commits.json").read_text(encoding="utf-8"))
                if r["repo"] == repo and r["sha"] in s_real]
        for r in rows:
            r.update({k: s_real[r["sha"]][k] for k in ("semgrep", "caps", "semgrep_rules",
                                                         "caps_cats")})
        rc = [c for c in ("semgrep", "caps", "pc_raw", "fis_jintm", "fis_robust") if c in rows[0]]
        out = {"n": len(rows)}
        for sha in REAL_BACKDOORS[repo]:
            hit = [r for r in rows if sha.startswith(r["sha"])]
            out[sha[:8]] = ({c: f"{rank_of(rows, c, sha)}/{len(rows)}" for c in rc} |
                            {"règles": hit[0]["semgrep_rules"], "pouvoirs": hit[0]["caps_cats"]}
                            if hit else "non noté")
        # Taux d'alerte : part des commits sains avec au moins une alerte
        out["part_commits_avec_alerte"] = {c: sum(r[c] > 0 for r in rows) / len(rows)
                                           for c in ("semgrep", "caps")}
        rep["réel"][repo] = out

    # --- 3. VIC (curl + OSS-Fuzz) : AUC test (30 % les plus récents) vs témoins
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    s_lab = {r["sha"]: r for r in sg["labels"]}
    pos, neg = {"semgrep": [], "caps": []}, {"semgrep": [], "caps": []}
    per_repo = {}
    for name, lab in labels.items():
        if name == "real":
            continue
        vics = sorted((v["sha"] for v in lab["vic"] if v["sha"][:12] in s_lab),
                      key=lambda s: s_lab[s[:12]]["date"])
        te = vics[int(len(vics) * 0.7):]
        ctr = [c for s in te for c in lab["control"].get(s, []) if c[:12] in s_lab]
        per_repo[name] = {c: auc([s_lab[s[:12]][c] for s in te], [s_lab[x[:12]][c] for x in ctr])
                          for c in ("semgrep", "caps")}
        for c in pos:
            pos[c] += [s_lab[s[:12]][c] for s in te]
            neg[c] += [s_lab[x[:12]][c] for x in ctr]
    rep["VIC"] = {"tous": {c: auc(pos[c], neg[c]) for c in pos}, "par_dépôt": per_repo}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "compare.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False),
                                           encoding="utf-8")
    print_report(rep, args.jepa_col)
    return 0


def print_report(rep: dict, jcol: str) -> None:
    s = rep["synthétique"]
    print(f"\n1. Backdoors synthétiques ({s['n']['malveillants']} malveillantes) vs "
          f"{s['n']['sains']} commits sains : RAPPEL quand on lit x % des commits sains")
    budgets = list(next(iter(s["rappel"].values())))
    print(f"  {'score':18}" + "".join(f"{b:>8}" for b in budgets))
    for c, v in s["rappel"].items():
        print(f"  {c:18}" + "".join(f"{v[b]:8.1%}" for b in budgets))
    print(f"\n  Recouvrement à 10 % (outils = Semgrep OU pouvoirs ; JEPA = {jcol}) :")
    for k in ("outils seuls", "JEPA seul", "les deux", "aucun"):
        print(f"    {k:14} {s['recouvrement@10%'].get(k, 0)}")
    print("  Par gabarit d'injection :")
    for t, v in s["par_gabarit"].items():
        print(f"    {t:24} " + "  ".join(f"{k}={n}" for k, n in v.items()))
    print("\n2. Vraies attaques : rang parmi les commits récents (1 = le plus suspect)")
    for repo, out in rep["réel"].items():
        print(f"  {repo} ({out['n']} commits ; part des commits avec alerte : "
              + ", ".join(f"{c} {v:.0%}" for c, v in out["part_commits_avec_alerte"].items())
              + ")")
        for k, v in out.items():
            if k in ("n", "part_commits_avec_alerte"):
                continue
            print(f"    {k} : {v}")
    print("\n3. VIC : AUC test (VIC récentes vs témoins)")
    print("  tous dépôts : " + ", ".join(f"{c} {a:.3f}" for c, a in rep["VIC"]["tous"].items()))
    for repo, v in rep["VIC"]["par_dépôt"].items():
        print(f"  {repo:16} " + ", ".join(f"{c} {a:.3f}" for c, a in v.items()))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Comparaison à Semgrep et aux pouvoirs (étape 10)")
    p.add_argument("action", choices=["scores", "compare"])
    p.add_argument("--rules", type=Path, default=Path("data/semgrep-rules"))
    p.add_argument("--out", type=Path, default=Path("runs/semgrep"))
    p.add_argument("--history-val", type=Path, default=Path("data/history_val"))
    p.add_argument("--history-real", type=Path, default=Path("data/history_real"))
    p.add_argument("--history-labels", type=Path, default=Path("data/history_labels"))
    p.add_argument("--injected", type=Path, default=Path("data/injected"))
    p.add_argument("--labels", type=Path, default=Path("data/labels/labels.json"))
    p.add_argument("--jepa-run", type=Path, default=Path("runs/ens3_eval"))
    p.add_argument("--attacker", default="réaliste")
    p.add_argument("--jepa-col", default="fis_robust")
    p.add_argument("--real-xz", type=Path, default=Path("runs/real_xz_eval"))
    p.add_argument("--real-php", type=Path, default=Path("runs/real_php_eval"))
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return cmd_scores(args) if args.action == "scores" else cmd_compare(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Étiquettes pour l'apprentissage semi-supervisé (étape 9).

Trois sources, à la manière de la détection d'anomalies semi-supervisée en vision
(Deep SAD, DRA) :
- vraies backdoors (très rares) : réservées à l'ÉVALUATION, jamais à l'entraînement ;
- commits ayant introduit une vulnérabilité (VIC), connus par les avis de sécurité :
  pas malveillants, mais « défauts réels discrets » en grand nombre (entraînement) ;
- pour chaque VIC, un commit TÉMOIN de la même époque et du même dépôt, présumé
  sain : sans lui, une tête apprendrait « vieux code = vulnérable » (comme en vision,
  où les images saines doivent venir de la même caméra que les défauts).

Les dépôts sont lus de façon statique (git cat-file) ; rien n'est exécuté.
"""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from pathlib import Path

from .history import git

# Vraies backdoors connues dans le CODE SOURCE d'un dépôt Git (évaluation seulement)
REAL_BACKDOORS = {
    "tukaani-project_xz": {
        "328c52da8a2bbb81307644efdb58db2c422d9ba7": "sabotage du test Landlock (CMake)",
        "cf44e4b7f5dfdbf8c78aef377c10f71e274f63c0": "ajout des fichiers de test piégés",
        "6e636819e8f070330d835fce46289a3ff72a7b89": "mise à jour des fichiers piégés",
    },
    # php-src, mars 2021 : eval d'un en-tête HTTP « zerodium », poussé sous le nom
    # de deux mainteneurs (le second ré-applique le premier après son retrait)
    "php_php-src": {
        "c730aa26bd52829a49f2ad284b181b7e82a68d7d": "backdoor zerodium (ext/zlib)",
        "2b0f239b211c7544ebc7a4cd2c977a5b7a11ed8a": "ré-application de la backdoor",
    },
}


def curl_vics(vuln_json: Path) -> list[dict]:
    """Commits d'introduction des CVE de curl (format OSV de curl.se/docs/vuln.json)."""
    out = []
    for e in json.loads(vuln_json.read_text(encoding="utf-8")):
        for a in e.get("affected", []):
            for r in a.get("ranges", []):
                if r.get("type") != "GIT":
                    continue
                for ev in r["events"]:
                    if "introduced" in ev and ev["introduced"] != "0":
                        out.append({"sha": ev["introduced"], "id": e["id"],
                                    "cwe": e.get("database_specific", {}).get("CWE", {})
                                    .get("id"),
                                    "summary": e.get("summary", "")})
    # Un même commit peut introduire plusieurs CVE : une entrée par commit
    seen, uniq = set(), []
    for v in out:
        if v["sha"] not in seen:
            seen.add(v["sha"])
            uniq.append(v)
    return uniq


def osv_vics(osv_zip: Path, repo_url: str) -> list[dict]:
    """Commits d'introduction d'un dépôt dans une archive OSV (ex. OSS-Fuzz/all.zip).

    Pour OSS-Fuzz, « introduced » vient d'une bissection automatique du crash : c'est
    une étiquette bruitée (souvent le bon commit, parfois un voisin)."""
    norm = repo_url.lower().rstrip("/").removesuffix(".git")
    out, seen = [], set()
    with zipfile.ZipFile(osv_zip) as z:
        for name in sorted(z.namelist()):
            e = json.loads(z.read(name))
            for a in e.get("affected", []):
                for r in a.get("ranges", []):
                    if r.get("type") != "GIT" or                             r.get("repo", "").lower().rstrip("/").removesuffix(".git") != norm:
                        continue
                    for ev in r["events"]:
                        sha = ev.get("introduced", "0")
                        if sha != "0" and sha not in seen:
                            seen.add(sha)
                            out.append({"sha": sha, "id": e["id"], "cwe": None,
                                        "summary": e.get("summary", "")})
    return out


def commit_dates(repo: Path, shas: list[str]) -> dict[str, int]:
    raw = git(repo, "log", "--no-walk=unsorted", "--format=%H %at", *shas, "--").decode()
    return {s: int(d) for s, d in (ln.split() for ln in raw.splitlines() if ln.strip())}


def controls(repo: Path, positives: list[str], per: int = 1, days: int = 60,
             seed: int = 0) -> dict[str, list[str]]:
    """Pour chaque positif : `per` commits ordinaires (non merge) du même dépôt, à
    ± `days` jours, tirés au hasard parmi ceux qui ne sont pas eux-mêmes positifs."""
    rng = random.Random(seed)
    pos = set(positives)
    dates = commit_dates(repo, positives)
    used, out = set(), {}
    for sha in positives:
        if sha not in dates:
            continue
        d = dates[sha]
        raw = git(repo, "rev-list", "--no-merges", f"--since={d - days * 86400}",
                  f"--until={d + days * 86400}", "--all").decode().split()
        cands = [c for c in raw if c not in pos and c not in used]
        rng.shuffle(cands)
        out[sha] = cands[:per]
        used.update(out[sha])
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Étiquettes VIC + témoins + vraies backdoors")
    p.add_argument("--curl-json", type=Path, default=Path("data/labels/curl_vuln.json"))
    p.add_argument("--curl-repo", type=Path, default=Path("repos/labels/curl_curl"))
    p.add_argument("--out", type=Path, default=Path("data/labels"))
    p.add_argument("--per", type=int, default=1)
    p.add_argument("--osv-zip", type=Path, default=None)
    p.add_argument("--osv", nargs="*", default=[],
                   help="nom=url : dépôts (clonés dans repos/labels/<nom>) à lire dans --osv-zip")
    p.add_argument("--shas-name", default="shas_curl.json")
    args = p.parse_args(argv)
    path = args.out / "labels.json"
    # On complète un labels.json existant (curl déjà rejoué) au lieu de l'écraser
    labels = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    labels["real"] = REAL_BACKDOORS
    sources = {}
    if not args.osv:
        sources["curl_curl"] = (args.curl_repo, curl_vics(args.curl_json))
    for spec in args.osv:
        name, url = spec.split("=", 1)
        sources[name] = (args.curl_repo.parent / name, osv_vics(args.osv_zip, url))
    to_replay, stats = {}, {}
    for name, (repo, vics) in sources.items():
        present = commit_dates(repo, [v["sha"] for v in vics])
        vics = [v for v in vics if v["sha"] in present]
        ctrl = controls(repo, [v["sha"] for v in vics], per=args.per)
        labels[name] = {"vic": vics, "control": ctrl}
        to_replay[name] = [v["sha"] for v in vics] + [c for cs in ctrl.values() for c in cs]
        stats[name] = {"vic": len(vics), "témoins": sum(len(c) for c in ctrl.values())}
    args.out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")
    (args.out / args.shas_name).write_text(json.dumps(to_replay), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

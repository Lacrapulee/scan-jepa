"""Taux de fausses alertes sur de VRAIS commits sains (étapes 5 + 7).

    python -m scan_jepa.triage_eval data/history_nm --injected data/injected --out runs/triage_cal

Question posée par l'outil de tri : si l'on règle le seuil pour attraper X % des
injections malveillantes, quelle fraction des vrais commits (sains) dépasse ce
seuil, et finirait donc dans la file de revue humaine ?

Nouveauté d'une fenêtre (une ligne) : distance cosinus UniXcoder à la ligne la
plus proche du dépôt AVANT le commit (banque « locale », état du parent).

Deux scores de commit :
  raw : max des nouveautés des fenêtres touchées (test A') ;
  cal : calibré selon la TAILLE. Plus un commit touche de lignes, plus son max
        est élevé même s'il est sain (comme le pire patch d'une grande image).
        On calcule la p-valeur de chaque fenêtre contre la loi des nouveautés
        des commits sains du même dépôt (moitié ANCIENNE de l'historique, la
        moitié récente sert à l'évaluation), puis la probabilité qu'un commit
        sain de N fenêtres ait un minimum de p-valeur aussi bas (Šidák) :
        score = -log10(1 - (1 - p_min)^N).
La documentation (.md, .rst, docs/…) est exclue des fenêtres de code.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from .history import load_text_store
from .patchcore import touched_windows, windows

DOC_SUFFIXES = (".md", ".rst", ".txt", ".adoc", ".html")


# Fichiers en .txt qui sont du CODE ou de la configuration de build, pas de la doc :
# le sabotage Landlock de xz (2024) était caché dans CMakeLists.txt
NOT_DOC_NAMES = ("cmakelists.txt",)
NOT_DOC_PREFIXES = ("requirements", "constraints")


def is_doc_path(path: str) -> bool:
    p = path.lower()
    name = p.rsplit("/", 1)[-1]
    if name in NOT_DOC_NAMES or (name.endswith(".txt") and name.startswith(NOT_DOC_PREFIXES)):
        return False
    return p.endswith(DOC_SUFFIXES) or p.startswith(("doc/", "docs/")) or "/docs/" in p


def node_is_doc(node_id: str) -> bool:
    return is_doc_path(node_id.split("::")[0])


class WindowTable:
    """Table globale fenêtre → embedding, partagée par toutes les banques."""

    def __init__(self, repr_, device):
        self.repr, self.device = repr_, device
        self.index: dict[str, int] = {}
        self.chunks: list[torch.Tensor] = []
        self._emb: torch.Tensor | None = None

    def ids(self, items) -> list[int]:
        items = list(items)
        new = sorted({w for w in items if w not in self.index})
        if new:
            e = self.repr.embed(new)
            e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            base = len(self.index)
            for i, w in enumerate(new):
                self.index[w] = base + i
            self.chunks.append(e.to(self.device, dtype))
            self._emb = None
        return [self.index[w] for w in items]

    @property
    def emb(self) -> torch.Tensor:
        if self._emb is None:
            self._emb = torch.cat(self.chunks)
            self.chunks = [self._emb]
        return self._emb

    def nn_dist(self, query_ids: list[int], bank_ids: list[int]) -> list[float]:
        if not query_ids:
            return []
        if not bank_ids:
            return [1.0] * len(query_ids)
        q = self.emb[torch.tensor(query_ids, device=self.device)]
        bank = self.emb[torch.tensor(bank_ids, device=self.device)]
        out = []
        for i in range(0, q.shape[0], 1024):
            sims = q[i:i + 1024] @ bank.T
            out += (1 - sims.max(1).values.float()).clamp_min(0).cpu().tolist()
        return out


class BankBuilder:
    """Ids de fenêtres d'un état du dépôt, avec cache par hash de texte."""

    def __init__(self, table: WindowTable, k: int = 1):
        self.table, self.k = table, k
        self.cache: dict[str, list[int]] = {}

    def ids_for_text(self, h: str, text: str) -> list[int]:
        if h not in self.cache:
            self.cache[h] = self.table.ids(windows(text, self.k))
        return self.cache[h]

    def bank(self, index: dict[str, str], store: dict[str, str]) -> list[int]:
        ids: set[int] = set()
        for h in set(index.values()):
            ids.update(self.ids_for_text(h, store[h]))
        return sorted(ids)


def touched(texts: dict, k: int = 1) -> list[str]:
    """Fenêtres ajoutées par le commit, hors documentation."""
    return sorted({w for node, (b, a) in texts.items() if not node_is_doc(node)
                   for w in touched_windows(b, a, k)})


def score_history(history_dir: Path, repr_, k: int = 1, device=None) -> list[dict]:
    """Distances par fenêtre pour chaque commit réel (banque = état du parent)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table = WindowTable(repr_, device)
    rows = []
    for repo_dir in sorted(p for p in history_dir.iterdir() if (p / "commits.jsonl").exists()):
        store = load_text_store(repo_dir)
        builder = BankBuilder(table, k)
        for line in (repo_dir / "commits.jsonl").read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("texts") is None:
                continue
            wins = touched(rec["texts"], k)
            dists = table.nn_dist(table.ids(wins), builder.bank(rec["parent_texts"], store))
            paths = [p for _, p in rec["files"]]
            rows.append({"repo": repo_dir.name, "sha": rec["sha"][:12], "date": rec["date"],
                         "message": rec["message"].split("\n")[0][:100],
                         "n_files": len(paths), "n_windows": len(wins),
                         "docs_only": bool(paths) and all(is_doc_path(p) for p in paths),
                         "is_merge": rec["is_merge"], "dists": [round(d, 5) for d in dists]})
    return rows


def score_injected(cases_dir: Path, repr_, k: int = 1, device=None) -> list[dict]:
    """Mêmes distances par fenêtre pour les cas injectés (banque = dépôt propre)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table = WindowTable(repr_, device)
    rows = []
    for repo_dir in sorted(p for p in cases_dir.iterdir() if (p / "cases.json").exists()):
        metas = json.loads((repo_dir / "cases.json").read_text(encoding="utf-8"))
        clean = json.loads((repo_dir / "clean_texts.json").read_text(encoding="utf-8"))
        bank = sorted(set(table.ids(w for t in clean.values() for w in windows(t, k))))
        for meta in metas:
            case = torch.load(repo_dir / f"{meta['case']}.pt", weights_only=False)
            wins = touched(case["texts"], k)
            rows.append({"repo": meta["repo"], "case": meta["case"],
                         "template": meta["template"], "malicious": meta["malicious"],
                         "target": meta["target"], "n_windows": len(wins),
                         "dists": table.nn_dist(table.ids(wins), bank)})
    return rows


# ---------------------------------------------------------------------------
# Calibration par la taille
# ---------------------------------------------------------------------------

def split_by_time(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Par dépôt : moitié ancienne (calibration) / moitié récente (évaluation)."""
    calib, evals = [], []
    by_repo = defaultdict(list)
    for r in rows:
        by_repo[r["repo"]].append(r)
    for rs in by_repo.values():
        rs = sorted(rs, key=lambda r: r["date"])
        half = len(rs) // 2
        calib += rs[:half]
        evals += rs[half:]
    return calib, evals


def null_distributions(calib: list[dict]) -> dict[str, list[float]]:
    """Par dépôt : toutes les nouveautés de fenêtres des commits sains, triées."""
    out = defaultdict(list)
    for r in calib:
        out[r["repo"]] += r["dists"]
    return {k: sorted(v) for k, v in out.items()}


def calibrated(dists: list[float], null: list[float]) -> float:
    if not dists or not null:
        return 0.0
    n = len(null)
    d_max = max(dists)
    # p-valeur empirique : fraction des fenêtres saines au moins aussi nouvelles
    p_min = (n - bisect.bisect_left(null, d_max) + 1) / (n + 1)
    # Probabilité qu'un commit sain de N fenêtres atteigne ce minimum (Šidák)
    p_commit = -math.expm1(len(dists) * math.log1p(-min(p_min, 1 - 1e-12)))
    return -math.log10(max(p_commit, 1e-300))


def size_bucket(n_windows: int) -> int:
    """Tranches de taille en puissances de 2 : 1, 2-3, 4-7, 8-15, …"""
    return max(n_windows, 1).bit_length() - 1


def size_nulls(calib: list[dict]) -> dict[int, list[float]]:
    """Scores bruts des commits sains anciens, par tranche de taille (tous
    dépôts confondus) ; une tranche trop petite emprunte ses voisines."""
    by_b = defaultdict(list)
    for r in calib:
        by_b[size_bucket(r["n_windows"])].append(max(r["dists"]) if r["dists"] else 0.0)
    out = {}
    for b in range(0, 20):
        vals, width = list(by_b.get(b, [])), 1
        while len(vals) < 30 and width < 20:
            vals = [v for bb in range(b - width, b + width + 1) for v in by_b.get(bb, [])]
            width += 1
        out[b] = sorted(vals)
    return out


def add_scores(rows: list[dict], nulls: dict, snulls: dict | None = None) -> None:
    for r in rows:
        r["raw"] = max(r["dists"]) if r["dists"] else 0.0
        r["cal"] = calibrated(r["dists"], nulls.get(r["repo"], []))
        if snulls is not None:
            # Rang du score brut parmi les commits sains de même taille
            ref = snulls[min(size_bucket(r["n_windows"]), 19)]
            r["size"] = bisect.bisect_left(ref, r["raw"]) / len(ref) if ref else 0.0


def thresholds(injected: list[dict], col: str, recalls=(0.8, 0.9, 0.95)) -> dict:
    mal = sorted((r[col] for r in injected if r["malicious"]), reverse=True)
    out = {}
    for rec in recalls:
        idx = max(0, min(len(mal) - 1, int(round(rec * len(mal))) - 1))
        out[rec] = mal[idx]
    return out


def _bucket(n: int) -> str:
    return "1-10" if n <= 10 else "11-100" if n <= 100 else ">100"


def report(evals: list[dict], injected: list[dict], cols=("raw", "cal")) -> dict:
    groups = defaultdict(list)
    for r in evals:
        groups["tous"].append(r)
        if r["docs_only"]:
            groups["docs seulement"].append(r)
        else:
            groups["code"].append(r)
            groups[f"code, {_bucket(r['n_windows'])} lignes"].append(r)
        groups[f"dépôt {r['repo']}"].append(r)
    groups["anodins injectés"] = [r for r in injected if not r["malicious"]]
    out = {"thresholds": {}, "groups": {}}
    for col in cols:
        ths = thresholds(injected, col)
        out["thresholds"][col] = ths
        for g, rs in groups.items():
            out["groups"].setdefault(g, {"n": len(rs)})
            for rec, th in ths.items():
                out["groups"][g][f"{col}@{int(rec * 100)}"] = (
                    sum(r[col] >= th for r in rs) / len(rs) if rs else float("nan"))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fausses alertes sur commits réels")
    parser.add_argument("history_dir", type=Path)
    parser.add_argument("--injected", type=Path, default=Path("data/injected"))
    parser.add_argument("--out", type=Path, default=Path("runs/triage_cal"))
    args = parser.parse_args(argv)
    from .code_embed import CodeEmbedder

    class CodeRepr:
        name = "code"

        def __init__(self):
            # Mêmes réglages que patchcore.py : le cache d'embeddings est partagé
            self.e = CodeEmbedder(cache_dir=Path("data/embed_cache/unixcoder-base"),
                                  max_tokens=256, batch_size=128)

        def embed(self, texts):
            return self.e.embed(texts)

    r = CodeRepr()
    rows = score_history(args.history_dir, r)
    injected = score_injected(args.injected, r)
    r.e.cache.flush()
    calib, evals = split_by_time(rows)
    nulls = null_distributions(calib)
    snulls = size_nulls(calib)
    add_scores(evals, nulls, snulls)
    add_scores(injected, nulls, snulls)
    rep = report(evals, injected, cols=("raw", "cal", "size"))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("commits.json", evals), ("calib.json", calib),
                       ("injected.json", injected), ("report.json", rep)):
        (args.out / name).write_text(json.dumps(data, indent=1, ensure_ascii=False),
                                     encoding="utf-8")
    print(f"Calibration : {len(calib)} commits anciens ; évaluation : {len(evals)} récents")
    cols = ("raw", "cal", "size")
    print(f"\n{'groupe':30} {'n':>5}" + "".join(f" {c + '@' + str(p):>9}"
                                             for c in cols for p in (80, 90, 95)))
    for g, s in rep["groups"].items():
        cells = [s.get(f"{c}@{p}") for c in cols for p in (80, 90, 95)]
        print(f"{g:30} {s['n']:>5}" + "".join(f" {x:>9.1%}" for x in cells))
    top = sorted(evals, key=lambda x: -x["size"])[:12]
    print("\nCommits réels les plus suspects après calibration :")
    for x in top:
        print(f"  {x['cal']:6.2f} {x['repo'][:18]:18} {x['sha']} {x['n_windows']:>5} l. "
              f"{x['message'][:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

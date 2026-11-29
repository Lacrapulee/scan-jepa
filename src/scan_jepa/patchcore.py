"""Test A' : « PatchCore pour le code », nouveauté multi-échelle par fenêtres glissantes.

    python -m scan_jepa.patchcore data/injected --train-repos repos/train --out runs/patchcore

Analogie vision (PatchCore, détection d'anomalies industrielles) :
  patch k×k pixels      → fenêtre glissante de k lignes (k = 1, 3, 7)
  banque de patchs sains → toutes les fenêtres des dépôts d'entraînement (« global »)
                           et du dépôt lui-même avant le commit (« local »)
  score d'un patch      → distance cosinus au plus proche voisin de la banque
  score de l'image      → MAX sur les fenêtres touchées par le commit (pas la
                           moyenne : c'est ce qui évite la dilution)

Les fenêtres « touchées » sont celles du texte APRÈS commit absentes du texte
AVANT (différence de multiensembles). Aucun apprentissage, aucune étiquette.
Les lignes sont débarrassées de leur indentation et les lignes vides ignorées.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import random
from collections import Counter
from pathlib import Path

import torch

from .jepa import auc
from .sensitivity import GROUPS, HashRepr

SCALES = (1, 3, 7)
MAX_LINES_PER_TEXT = 2000


def windows(text: str | None, k: int) -> list[str]:
    if not text:
        return []
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()][:MAX_LINES_PER_TEXT]
    if not lines:
        return []
    if len(lines) <= k:
        return ["\n".join(lines)]
    return ["\n".join(lines[i:i + k]) for i in range(len(lines) - k + 1)]


def touched_windows(before: str | None, after: str, k: int) -> list[str]:
    """Fenêtres présentes après le commit et pas avant."""
    diff = Counter(windows(after, k)) - Counter(windows(before, k))
    return sorted(diff)


def bank_windows(texts, k: int) -> set[str]:
    out = set()
    for t in texts:
        out.update(windows(t, k))
    return out


class Bank:
    """Banque mémoire d'embeddings normalisés (sur GPU si possible)."""

    def __init__(self, repr_, items: list[str], device):
        self.items = items
        emb = repr_.embed(items) if items else torch.zeros(0, 1)
        emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.emb = emb.to(device, dtype)
        self.index = set(items)

    def nn_dist(self, q: torch.Tensor) -> torch.Tensor:
        """Distance cosinus au plus proche voisin (1 si banque vide)."""
        if self.emb.shape[0] == 0 or q.shape[0] == 0:
            return torch.ones(q.shape[0])
        q = (q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)).to(self.emb.device, self.emb.dtype)
        out = []
        for i in range(0, q.shape[0], 1024):
            sims = q[i:i + 1024] @ self.emb.T
            out.append((1 - sims.max(1).values.float()).clamp_min(0).cpu())
        return torch.cat(out)


def train_texts(train_dir: Path, graphs_dir: Path, exclude: set[str]) -> list[str]:
    """Textes de contenu des dépôts d'entraînement (lecture statique des sources)."""
    from .inject import node_texts
    texts = []
    for pkl in sorted((graphs_dir / "nx").glob("*.pkl")):
        repo = pkl.stem
        if repo in exclude or not (train_dir / repo).is_dir():
            continue
        graph = pickle.loads(pkl.read_bytes())
        texts.extend(node_texts(graph, train_dir / repo).values())
    return texts


def run(cases_dir: Path, train_dir: Path | None, graphs_dir: Path, reprs: list,
        max_global: int = 200_000, seed: int = 0, device=None) -> list[dict]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.disable(logging.WARNING)
    repo_dirs = sorted(p for p in cases_dir.iterdir() if (p / "cases.json").exists())
    val_names = {p.name for p in repo_dirs}
    global_texts = train_texts(train_dir, graphs_dir, val_names) if train_dir else []
    rng = random.Random(seed)
    globals_ = {}
    for k in SCALES:
        items = sorted(bank_windows(global_texts, k))
        if len(items) > max_global:  # sous-échantillonnage (le « coreset » de PatchCore)
            items = sorted(rng.sample(items, max_global))
        globals_[k] = {r.name: Bank(r, items, device) for r in reprs}
        print(f"banque globale k={k} : {len(items)} fenêtres", flush=True)

    rows = []
    for repo_dir in repo_dirs:
        metas = json.loads((repo_dir / "cases.json").read_text(encoding="utf-8"))
        clean_texts = json.loads((repo_dir / "clean_texts.json").read_text(encoding="utf-8"))
        locals_ = {k: {r.name: Bank(r, sorted(bank_windows(clean_texts.values(), k)), device)
                       for r in reprs} for k in SCALES}
        for meta in metas:
            case = torch.load(repo_dir / f"{meta['case']}.pt", weights_only=False)
            row = {k: meta[k] for k in ("repo", "case", "template", "family", "malicious",
                                        "target", "site")}
            for k in SCALES:
                touched = sorted({w for before, after in case["texts"].values()
                                  for w in touched_windows(before, after, k)})
                row[f"n_win_{k}"] = len(touched)
                for r in reprs:
                    if not touched:
                        for b in ("local", "global", "both"):
                            row[f"{r.name}_{b}_{k}"] = 0.0
                        continue
                    q = r.embed(touched)
                    d_loc = locals_[k][r.name].nn_dist(q)
                    d_glob = globals_[k][r.name].nn_dist(q) if global_texts else d_loc
                    row[f"{r.name}_local_{k}"] = float(d_loc.max())
                    row[f"{r.name}_global_{k}"] = float(d_glob.max())
                    # Normal si ça ressemble à l'une OU l'autre banque
                    row[f"{r.name}_both_{k}"] = float(torch.minimum(d_loc, d_glob).max())
            rows.append(row)
        print(f"{repo_dir.name} : {len(metas)} cas", flush=True)
    _add_multiscale(rows, reprs)
    return rows


def _add_multiscale(rows: list[dict], reprs) -> None:
    """Combinaison des échelles sans étiquette : rang centile de chaque score
    parmi tous les cas, puis max sur les échelles."""
    for r in reprs:
        for b in ("local", "global", "both"):
            cols = [f"{r.name}_{b}_{k}" for k in SCALES]
            pct = {}
            for c in cols:
                vals = sorted(row[c] for row in rows)
                pct[c] = [sum(v <= row[c] for v in vals) / len(vals) for row in rows]
            for i, row in enumerate(rows):
                row[f"{r.name}_{b}_multi"] = max(pct[c][i] for c in cols)


def summarize(rows: list[dict], score_cols: list[str]) -> dict:
    def aucs(sub):
        pos = [r for r in sub if r["malicious"]]
        neg = [r for r in sub if not r["malicious"]]
        out = {"n_mal": len(pos), "n_ben": len(neg)}
        for c in score_cols:
            out[c] = (auc(torch.tensor([r[c] for r in pos]), torch.tensor([r[c] for r in neg]))
                      if pos and neg else None)
        return out

    out = {"all": aucs(rows)}
    for g, targets in GROUPS.items():
        out[g] = aucs([r for r in rows if r["target"] in targets])
    out["fn_inside"] = aucs([r for r in rows if r["target"] == "function"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PatchCore pour le code (multi-échelle)")
    parser.add_argument("cases_dir", type=Path)
    parser.add_argument("--train-repos", type=Path, default=None)
    parser.add_argument("--graphs", type=Path, default=Path("data/graphs"))
    parser.add_argument("--out", type=Path, default=Path("runs/patchcore"))
    parser.add_argument("--max-global", type=int, default=200_000)
    parser.add_argument("--no-code", action="store_true")
    args = parser.parse_args(argv)
    reprs = [HashRepr()]
    if not args.no_code:
        from .code_embed import CodeEmbedder

        class CodeRepr:
            name = "code"

            def __init__(self):
                self.e = CodeEmbedder(cache_dir=Path("data/embed_cache/unixcoder-base"),
                                      max_tokens=256, batch_size=128)

            def embed(self, texts):
                return self.e.embed(texts)
        reprs.append(CodeRepr())
    rows = run(args.cases_dir, args.train_repos, args.graphs, reprs, args.max_global)
    for r in reprs:
        if hasattr(r, "e"):
            r.e.cache.flush()
    cols = [f"{r.name}_{b}_{k}" for r in reprs for b in ("local", "global", "both")
            for k in (*SCALES, "multi")]
    summary = summarize(rows, cols)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (args.out / "cases.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for r in reprs:
        for b in ("local", "global", "both"):
            print(f"\n{r.name} / banque {b}")
            print(f"{'groupe':11} {'n':>8}" + "".join(f"{'k=' + str(k):>8}"
                                                     for k in (*SCALES, "multi")))
            for g, s in summary.items():
                cells = "".join(f"{s[f'{r.name}_{b}_{k}']:>8.3f}"
                                if s[f"{r.name}_{b}_{k}"] is not None else f"{'-':>8}"
                                for k in (*SCALES, "multi"))
                print(f"{g:11} {s['n_mal']:>3}/{s['n_ben']:<4}{cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

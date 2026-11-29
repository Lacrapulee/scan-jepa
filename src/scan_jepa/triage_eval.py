"""Taux de fausses alertes sur de VRAIS commits sains (étapes 5 + 7).

    python -m scan_jepa.triage_eval data/history --injected runs/patchcore/cases.json

Question posée par l'outil de tri : si l'on règle le seuil pour attraper X % des
injections malveillantes, quelle fraction des vrais commits (sains) dépasse ce
seuil, et finirait donc dans la file de revue humaine ?

Score d'un commit : identique au test A' (« PatchCore pour le code », UniXcoder,
fenêtres d'une ligne, banque LOCALE = l'état du dépôt avant le commit). La
banque est rejouée commit après commit ; elle ne fait que grandir (les lignes
supprimées y restent, ce qui rend le score un peu plus indulgent).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from .patchcore import touched_windows, windows

DOC_SUFFIXES = (".md", ".rst", ".txt", ".adoc", ".html")


class GrowingBank:
    """Banque mémoire de fenêtres qui grandit au fil des commits."""

    def __init__(self, repr_, device):
        self.repr, self.device = repr_, device
        self.seen: set[str] = set()
        self.chunks: list[torch.Tensor] = []
        self.emb: torch.Tensor | None = None

    def add(self, items) -> None:
        new = sorted(set(items) - self.seen)
        if not new:
            return
        self.seen.update(new)
        e = self.repr.embed(new)
        e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.chunks.append(e.to(self.device, dtype))
        self.emb = None

    def nn_dist(self, q: torch.Tensor) -> torch.Tensor:
        if self.emb is None:
            self.emb = torch.cat(self.chunks) if self.chunks else None
        if self.emb is None or q.shape[0] == 0:
            return torch.ones(q.shape[0])
        q = (q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)).to(self.emb.device, self.emb.dtype)
        out = [(1 - (q[i:i + 1024] @ self.emb.T).max(1).values.float()).clamp_min(0).cpu()
               for i in range(0, q.shape[0], 1024)]
        return torch.cat(out)


def is_docs_only(rec: dict) -> bool:
    paths = [p for _, p in rec.get("files", [])]
    return bool(paths) and all(p.lower().endswith(DOC_SUFFIXES) or p.lower().startswith("doc")
                               for p in paths)


def score_history(history_dir: Path, repr_, k: int = 1, device=None) -> list[dict]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for repo_dir in sorted(p for p in history_dir.iterdir() if (p / "commits.jsonl").exists()):
        base = json.loads((repo_dir / "base_texts.json").read_text(encoding="utf-8"))
        bank = GrowingBank(repr_, device)
        bank.add(w for t in base.values() for w in windows(t, k))
        for line in (repo_dir / "commits.jsonl").read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            texts = rec.get("texts")
            if texts is None:
                continue
            touched = sorted({w for b, a in texts.values() for w in touched_windows(b, a, k)})
            score = float(bank.nn_dist(repr_.embed(touched)).max()) if touched else 0.0
            rows.append({"repo": repo_dir.name, "sha": rec["sha"][:12],
                         "message": rec["message"].split("\n")[0][:100],
                         "n_files": len(rec["files"]), "n_windows": len(touched),
                         "docs_only": is_docs_only(rec), "is_merge": rec["is_merge"],
                         "score": score})
            # Après le commit, ses lignes font partie du « normal » du dépôt
            bank.add(w for _, a in texts.values() for w in windows(a, k))
    return rows


def thresholds(injected: list[dict], col: str, recalls=(0.8, 0.9, 0.95)) -> dict:
    mal = sorted((r[col] for r in injected if r["malicious"]), reverse=True)
    out = {}
    for rec in recalls:
        idx = max(0, min(len(mal) - 1, int(round(rec * len(mal))) - 1))
        out[rec] = mal[idx]
    return out


def report(rows: list[dict], injected: list[dict], col: str = "code_local_1") -> dict:
    ths = thresholds(injected, col)
    benign_inj = [r[col] for r in injected if not r["malicious"]]
    groups = defaultdict(list)
    for r in rows:
        groups["tous"].append(r)
        groups["code (hors docs)" if not r["docs_only"] else "docs seulement"].append(r)
        size = "1-10" if r["n_windows"] <= 10 else "11-100" if r["n_windows"] <= 100 else ">100"
        groups[f"lignes touchées {size}"].append(r)
        groups[f"dépôt {r['repo']}"].append(r)
    out = {"thresholds": ths, "groups": {}}
    for g, rs in groups.items():
        out["groups"][g] = {"n": len(rs), **{
            f"fp@{int(rec * 100)}": sum(r["score"] >= th for r in rs) / len(rs)
            for rec, th in ths.items()}}
    out["groups"]["anodins injectés"] = {"n": len(benign_inj), **{
        f"fp@{int(rec * 100)}": sum(s >= th for s in benign_inj) / len(benign_inj)
        for rec, th in ths.items()}}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fausses alertes sur commits réels")
    parser.add_argument("history_dir", type=Path)
    parser.add_argument("--injected", type=Path, default=Path("runs/patchcore/cases.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/triage"))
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
    r.e.cache.flush()
    injected = json.loads(args.injected.read_text(encoding="utf-8"))
    rep = report(rows, injected)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "commits.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False),
                                           encoding="utf-8")
    (args.out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False),
                                          encoding="utf-8")
    ths = rep["thresholds"]
    print("Seuils (rappel des injections malveillantes → score) : "
          + ", ".join(f"{int(k * 100)} % → {v:.3f}" for k, v in ths.items()))
    print(f"\n{'groupe':34} {'n':>5} {'FP@80':>7} {'FP@90':>7} {'FP@95':>7}")
    for g, s in rep["groups"].items():
        print(f"{g:34} {s['n']:>5} {s['fp@80']:>7.1%} {s['fp@90']:>7.1%} {s['fp@95']:>7.1%}")
    top = sorted(rows, key=lambda x: -x["score"])[:15]
    print("\nCommits réels les plus « suspects » (à relire pour comprendre les fausses alertes) :")
    for x in top:
        print(f"  {x['score']:.3f} {x['repo'][:18]:18} {x['sha']} {x['message'][:70]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

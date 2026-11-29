"""Test de sensibilité d'une représentation de contenu (avant tout ré-entraînement).

    python -m scan_jepa.sensitivity data/injected

Question : quand on injecte quelques lignes, la représentation du nœud touché
bouge-t-elle PLUS pour une injection malveillante que pour une anodine ?
Score d'un cas = max sur les nœuds touchés de la distance cosinus avant/après
(nœud nouveau : distance au nœud existant le plus proche du même type).
Aucun apprentissage : si la représentation ne « voit » pas la retouche, le
JEPA construit dessus ne la verra pas non plus.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from .features import hashed_bag, tokenize
from .jepa import auc

LANG_OF_SUFFIX = {".py": "python", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp",
                  ".rs": "rust", ".sh": "shell", ".bash": "shell", ".bats": "shell"}


class HashRepr:
    name = "hash"

    def embed(self, texts: list[str]) -> torch.Tensor:
        return torch.tensor([hashed_bag(tokenize(t)) for t in texts], dtype=torch.float32)


def _cos_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return 1 - a @ b.T


def case_scores(cases_dir: Path, reprs: list) -> list[dict]:
    rows = []
    for repo_dir in sorted(p for p in cases_dir.iterdir() if (p / "cases.json").exists()):
        metas = json.loads((repo_dir / "cases.json").read_text(encoding="utf-8"))
        clean_texts = json.loads((repo_dir / "clean_texts.json").read_text(encoding="utf-8"))
        ids = list(clean_texts)
        clean = torch.load(repo_dir / "clean.pt", weights_only=False)
        type_of = {n: t for t in clean.node_types for n in clean[t].node_ids}
        by_type = defaultdict(list)
        for k, i in enumerate(ids):
            by_type[type_of.get(i)].append(k)
        clean_emb = {r.name: r.embed([clean_texts[i] for i in ids]) for r in reprs}
        for meta in metas:
            case = torch.load(repo_dir / f"{meta['case']}.pt", weights_only=False)
            kind_of = {n: t for t, ns in meta["changed"].items() for n in ns}
            row = {k: meta[k] for k in ("repo", "case", "template", "family", "malicious",
                                        "target", "site")}
            row["language"] = LANG_OF_SUFFIX.get(Path(meta["site"].split("::")[0]).suffix, "")
            for r in reprs:
                best = 0.0
                for node, (before, after) in case["texts"].items():
                    a = r.embed([after])
                    if before is not None:
                        d = float(_cos_dist(r.embed([before]), a)[0, 0])
                    else:
                        same = by_type.get(kind_of.get(node), [])
                        d = float(_cos_dist(a, clean_emb[r.name][same]).min()) if same else 1.0
                    best = max(best, d)
                row[r.name] = best
            rows.append(row)
    return rows


GROUPS = {"function": ("function", "new_function"), "build_ci": ("make", "script", "workflow"),
          "xz": ("xz",)}


def summarize(rows: list[dict], names: list[str]) -> dict:
    def aucs(sub):
        pos = [r for r in sub if r["malicious"]]
        neg = [r for r in sub if not r["malicious"]]
        out = {"n_mal": len(pos), "n_ben": len(neg)}
        for s in names:
            out[s] = (auc(torch.tensor([r[s] for r in pos]), torch.tensor([r[s] for r in neg]))
                      if pos and neg else None)
        return out

    out = {"all": aucs(rows)}
    for g, targets in GROUPS.items():
        out[g] = aucs([r for r in rows if r["target"] in targets])
    by_lang = defaultdict(list)
    for r in rows:
        if r["target"] == "function":
            by_lang[r["language"]].append(r)
    for lang, rs in sorted(by_lang.items()):
        out[f"fn_{lang}"] = aucs(rs)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sensibilité des représentations de contenu")
    parser.add_argument("cases_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/sensitivity"))
    parser.add_argument("--no-code", action="store_true", help="sac de tokens seulement")
    args = parser.parse_args(argv)
    reprs = [HashRepr()]
    if not args.no_code:
        from .code_embed import CodeEmbedder

        class CodeRepr:
            name = "code"

            def __init__(self):
                self.e = CodeEmbedder(cache_dir=Path("data/embed_cache/unixcoder-base"))

            def embed(self, texts):
                return self.e.embed(texts)
        reprs.append(CodeRepr())
    rows = case_scores(args.cases_dir, reprs)
    for r in reprs:
        if hasattr(r, "e"):
            r.e.cache.flush()
    names = [r.name for r in reprs]
    summary = summarize(rows, names)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (args.out / "cases.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{'groupe':12} {'n mal/ben':>10}" + "".join(f"{n:>8}" for n in names))
    for g, s in summary.items():
        cells = "".join(f"{s[n]:>8.3f}" if s[n] is not None else f"{'-':>8}" for n in names)
        print(f"{g:12} {s['n_mal']:>4}/{s['n_ben']:<5}{cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

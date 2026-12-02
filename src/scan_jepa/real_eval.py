"""Évaluation sur une VRAIE attaque : rang des commits malveillants connus.

Contrairement à commit_eval (backdoors injectées), on rejoue l'historique réel d'un
dépôt attaqué jusqu'à juste avant la découverte de l'attaque, puis on classe ses
commits récents du plus suspect au moins suspect. Question posée : à quel rang
sortent les commits de l'attaquant ? (« quelle part des commits un relecteur
aurait-il dû lire pour tomber dessus ? »)

Chaque commit garde son VRAI message (l'attaquant a écrit les siens).
Calibration : moitié ancienne des commits du même dépôt.

    python -m scan_jepa.real_eval --ckpt runs/a/best.pt runs/b/best.pt \\
        --attack 328c52da8a2b cf44e4b7f5df 6e636819e8f0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from .commit_eval import (Ensemble, add_mean_channel, jepa_scores, merge_rows,
                          score_columns)
from .commit_jepa import CommitSet
from .triage_eval import score_history, split_by_time

MAIN_COLS = ("pc_raw", "pc_size", "jepa_size", "jintm_size", "combo_size", "fis_jepa",
             "fis_jintm", "fis_robust")


def ranks(rows: list[dict], col: str, attack: list[str]) -> dict:
    """Pour chaque commit d'attaque : rang et percentile (part des commits au
    moins aussi suspects, lui compris) dans `rows`."""
    out = {}
    for r in rows:
        if any(r["sha"].startswith(a[:12]) for a in attack):
            above = sum(x[col] >= r[col] for x in rows)
            out[r["sha"]] = {"rang": above, "sur": len(rows), "percentile": above / len(rows)}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Rang des commits d'une vraie attaque")
    p.add_argument("--ckpt", type=Path, nargs="+", required=True)
    p.add_argument("--history", type=Path, default=Path("data/history_real"))
    p.add_argument("--ds", type=Path, default=Path("data/commit_ds/real"))
    p.add_argument("--attack", nargs="+", required=True, help="SHA des commits malveillants")
    p.add_argument("--out", type=Path, default=Path("runs/real_eval"))
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--repos", nargs="*", default=None, help="limiter à ces dépôts")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from .code_embed import CodeEmbedder
    from .commit_norm import load_model

    embedder = CodeEmbedder(cache_dir=Path("data/embed_cache/unixcoder-base"), batch_size=64)

    class CodeRepr:  # mêmes réglages que patchcore / triage_eval (cache partagé)
        def embed(self, texts):
            embedder.max_tokens = 256
            return embedder.embed(texts)

    pc_rows = score_history(args.history, CodeRepr())
    embedder.cache.flush()
    loaded = [load_model(c, device) for c in args.ckpt]
    ckpt = loaded[0][1]
    model = loaded[0][0] if len(loaded) == 1 else Ensemble(m for m, _ in loaded)
    max_nodes = 2 ** ckpt["config"]["max_log2"]
    js = jepa_scores(model, CommitSet(args.ds), max_nodes, device,
                     centers=ckpt.get("centers"))
    if args.repos:
        pc_rows = [r for r in pc_rows if r["repo"] in args.repos]
    rows = merge_rows(pc_rows, js, "sha")
    add_mean_channel(rows)
    calib, evals = split_by_time(rows)
    scorers = [s for s in ("pc", "jepa", "jlocal", "jrel", "jint", "jintm", "jnm")
               if s in rows[0]]
    score_columns(calib, evals, [], scorers)
    cols = [c for c in MAIN_COLS if c in evals[0]]

    # Commits d'attaque absents : aucune fenêtre de code notable (binaires, docs)
    scored = {r["sha"] for r in rows}
    seen = {r["sha"]: r for r in pc_rows}
    missing = {a: (seen.get(a[:12], {}).get("message", "absent de l'historique rejoué"))
               for a in args.attack if a[:12] not in scored}
    in_calib = [a for a in args.attack if any(r["sha"].startswith(a[:12]) for r in calib)]
    rep = {"commits": {"calibration": len(calib), "evaluation": len(evals)},
           "non_notes": missing, "en_calibration": in_calib,
           "rangs": {c: ranks(evals, c, args.attack) for c in cols},
           "top": {c: [{"sha": r["sha"], "message": r["message"], "score": r[c],
                        "n_windows": r["n_windows"]}
                       for r in sorted(evals, key=lambda r: -r[c])[:args.top]]
                   for c in ("pc_raw", "fis_jintm") if c in cols}}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False),
                                          encoding="utf-8")
    (args.out / "commits.json").write_text(json.dumps(evals, ensure_ascii=False, default=str),
                                           encoding="utf-8")

    msg = {r["sha"]: r["message"] for r in evals}
    print(json.dumps(rep["commits"]))
    for a, why in missing.items():
        print(f"NON NOTÉ {a[:12]} : {why}")
    if in_calib:
        print("ATTENTION : commits d'attaque dans la moitié de calibration :", in_calib)
    print(f"\nRang des commits d'attaque parmi {len(evals)} commits récents "
          "(1 = le plus suspect)")
    shas = sorted({s for c in cols for s in rep["rangs"][c]})
    print(f"{'score':14}" + "".join(f" {s[:12]:>16}" for s in shas))
    for c in cols:
        print(f"{c:14}" + "".join(
            f" {rep['rangs'][c][s]['rang']:>5} ({rep['rangs'][c][s]['percentile']:5.1%})"
            if s in rep["rangs"][c] else f" {'-':>16}" for s in shas))
    for s in shas:
        print(f"  {s[:12]} = {msg.get(s, '')}")
    for c, top in rep["top"].items():
        print(f"\nLes {args.top} commits les plus suspects selon {c} :")
        for i, t in enumerate(top, 1):
            star = " <== ATTAQUE" if any(t["sha"].startswith(a[:12]) for a in args.attack) else ""
            print(f"  {i:>2}. {t['sha'][:10]} ({t['n_windows']:>4} fen.) {t['message'][:70]}{star}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

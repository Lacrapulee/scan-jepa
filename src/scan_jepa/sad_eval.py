"""Expérience semi-supervisée (étape 9) : JEPA gelé + tête Deep SAD.

Entraînement : fenêtres de commits sains (dépôts d'entraînement + témoins) et commits
ayant introduit une CVE dans curl (étiquettes faibles, MIL), découpés dans le TEMPS :
les CVE les plus récentes servent de test.

Trois scores comparés : JEPA brut (surprise max), SVDD (même tête SANS étiquettes) et
SAD (avec étiquettes). Trois jeux de test :
  1. VIC récentes de curl vs leurs témoins ;
  2. témoin synthétique : backdoors injectées vs commits sains des dépôts de validation ;
  3. vraies attaques (xz, php-src) : rang des commits malveillants dans leur dépôt.

    python -m scan_jepa.sad_eval --ckpt runs/cjepa_intent/best.pt
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

from .commit_jepa import CommitSet
from .labels import REAL_BACKDOORS
from .sad_head import auc, commit_score, train_sad, window_features


def jepa_raw(feats: torch.Tensor) -> float:
    """Surprise JEPA max du commit (dernière colonne des features)."""
    return float(feats[:, -1].float().max())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="JEPA gelé + Deep SAD (étape 9)")
    p.add_argument("--ckpt", type=Path, default=Path("runs/cjepa_intent/best.pt"))
    p.add_argument("--train-ds", type=Path, default=Path("data/commit_ds/train"))
    p.add_argument("--labels-ds", type=Path, default=Path("data/commit_ds/labels"))
    p.add_argument("--labels", type=Path, default=Path("data/labels/labels.json"))
    p.add_argument("--val-ds", type=Path, default=Path("data/commit_ds/val"))
    p.add_argument("--injected-ds", type=Path, default=Path("data/commit_ds/injected"))
    p.add_argument("--real-ds", type=Path, default=Path("data/commit_ds/real"))
    p.add_argument("--normals", type=int, default=1500, help="commits sains d'entraînement")
    p.add_argument("--test-frac", type=float, default=0.3)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--eta", type=float, default=1.0)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("runs/sad_eval"))
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from .commit_norm import load_model
    model, ckpt = load_model(args.ckpt, device)
    max_nodes = 2 ** ckpt["config"]["max_log2"]
    rng = random.Random(0)

    def feats_of(cset, items=None, mw=64):
        return window_features(model, cset, max_nodes, device, items=items, max_windows=mw)

    # --- sains d'entraînement (dépôts d'entraînement du JEPA)
    tset = CommitSet(args.train_ds)
    t_items = rng.sample(tset.items, min(args.normals, len(tset.items)))
    normal = list(feats_of(tset, t_items, mw=16).values())
    print(f"sains d'entraînement : {len(normal)} commits", flush=True)

    # --- curl : VIC + témoins, découpage temporel
    labels = json.loads(args.labels.read_text(encoding="utf-8"))["curl_curl"]
    vic = {v["sha"] for v in labels["vic"]}
    ctrl_of = labels["control"]
    lset = CommitSet(args.labels_ds)
    lfeats = feats_of(lset)
    by_sha = {lset.sample(it)[1]["sha"]: (it, lset.sample(it)[1]["date"]) for it in lfeats}
    vics = sorted((s for s in vic if s in by_sha), key=lambda s: by_sha[s][1])
    cut = int(len(vics) * (1 - args.test_frac))
    split = {"train": vics[:cut], "test": vics[cut:]}

    def ctrls(shas):
        return [c for s in shas for c in ctrl_of.get(s, []) if c in by_sha]
    anomal = [lfeats[by_sha[s][0]] for s in split["train"]]
    normal_tr = normal + [lfeats[by_sha[c][0]] for c in ctrls(split["train"])]
    test_pos = [lfeats[by_sha[s][0]] for s in split["test"]]
    test_neg = [lfeats[by_sha[c][0]] for c in ctrls(split["test"])]
    print(f"VIC curl : {len(anomal)} entraînement, {len(test_pos)} test "
          f"(témoins test : {len(test_neg)})", flush=True)

    # --- témoin synthétique
    vset, iset = CommitSet(args.val_ds), CommitSet(args.injected_ds)
    vfeats = list(feats_of(vset).values())
    ifeats = feats_of(iset)
    inj_mal = [f for it, f in ifeats.items() if iset.sample(it)[1].get("malicious")]

    # --- vraies attaques
    real = {}
    if args.real_ds.exists():
        rset = CommitSet(args.real_ds)
        rfeats = feats_of(rset)
        for it, f in rfeats.items():
            repo, smp = rset.sample(it)
            real.setdefault(repo["name"], []).append((smp["sha"], smp["date"], f))

    def evaluate(score) -> dict:
        res = {"vic_auc": auc([score(f) for f in test_pos], [score(f) for f in test_neg]),
               "synth_auc": auc([score(f) for f in inj_mal], [score(f) for f in vfeats])}
        for repo, rows in real.items():
            rows = sorted(rows, key=lambda r: r[1])
            recent = rows[len(rows) // 2:]  # même convention que real_eval
            sc = [(s, score(f)) for s, _, f in recent]
            for bad in REAL_BACKDOORS.get(repo, {}):
                mine = [v for s, v in sc if s == bad]
                if mine:
                    rank = sum(v >= mine[0] for _, v in sc)
                    res[f"{repo}:{bad[:8]}"] = f"{rank}/{len(sc)}"
                else:
                    res[f"{repo}:{bad[:8]}"] = "non noté"
        return res

    report = {"JEPA brut": evaluate(jepa_raw)}
    for name, an in (("SVDD (sans étiquettes)", []), ("SAD (VIC curl)", anomal)):
        runs = []
        for seed in range(args.seeds):
            head = train_sad(normal_tr, an, device, steps=args.steps, eta=args.eta, seed=seed)
            head = head.cpu()
            runs.append(evaluate(lambda f, h=head: commit_score(h, f)))
        # Moyenne des AUC sur les graines ; rangs de la première graine et de chacune
        agg = {k: sum(r[k] for r in runs) / len(runs) for k in ("vic_auc", "synth_auc")}
        for k in runs[0]:
            if k not in agg:
                agg[k] = " | ".join(r[k] for r in runs)
        report[name] = agg
        print(f"{name} : terminé", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False),
                                          encoding="utf-8")
    print("\nAUC : VIC récentes de curl vs témoins | backdoors synthétiques vs sains")
    for name, r in report.items():
        print(f"  {name:24} {r['vic_auc']:.3f} | {r['synth_auc']:.3f}")
    keys = [k for k in report["JEPA brut"] if ":" in k]
    if keys:
        print("\nRang des vraies backdoors (1 = le plus suspect ; une valeur par graine)")
        for k in keys:
            print(f"  {k}")
            for name, r in report.items():
                print(f"    {name:24} {r[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

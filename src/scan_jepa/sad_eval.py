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
import bisect
import json
import math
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


def to_ranks(scores: list[float]) -> list[float]:
    """Rang moyen (0..1) de chaque score : rend comparables des graines d'échelles
    différentes avant de les moyenner."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    r = [0.0] * len(scores)
    for k, i in enumerate(order):
        r[i] = k / max(1, len(scores) - 1)
    return r


def calibrated(score, calib: list):
    """Score -> -log(1 - rang parmi des commits sains de calibration).

    Comme `fisher` de commit_eval : met deux scores d'échelles différentes sur la
    même échelle (« à quel point c'est rare chez les sains ») avant de les sommer."""
    ref = sorted(score(f) for f in calib)

    def cdf(f):
        x = score(f)
        lo, hi = bisect.bisect_left(ref, x), bisect.bisect_right(ref, x)
        return -math.log(1 - (lo + 0.5 * (hi - lo)) / (len(ref) + 1))
    return cdf


def bootstrap_auc(pos: dict, neg: dict, ref: str, n: int = 2000, seed: int = 0) -> dict:
    """pos / neg : {méthode: [scores]} sur les MÊMES commits (bootstrap apparié).
    Renvoie {méthode: (auc, ic_bas, ic_haut, diff_ic_bas, diff_ic_haut)} ; diff = vs ref."""
    rng = random.Random(seed)
    npos, nneg = len(pos[ref]), len(neg[ref])
    draws = {m: [] for m in pos}
    diffs = {m: [] for m in pos}
    for _ in range(n):
        ip = [rng.randrange(npos) for _ in range(npos)]
        ineg = [rng.randrange(nneg) for _ in range(nneg)]
        a = {m: auc([pos[m][i] for i in ip], [neg[m][i] for i in ineg]) for m in pos}
        for m in pos:
            draws[m].append(a[m])
            diffs[m].append(a[m] - a[ref])
    out = {}
    for m in pos:
        d, f = sorted(draws[m]), sorted(diffs[m])
        lo, hi = int(0.025 * n), int(0.975 * n) - 1
        out[m] = (auc(pos[m], neg[m]), d[lo], d[hi], f[lo], f[hi])
    return out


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
    p.add_argument("--calib", type=int, default=500,
                   help="commits sains de calibration pour la fusion (hors entraînement)")
    p.add_argument("--label-repos", nargs="*", default=None,
                   help="dépôts étiquetés à utiliser (défaut : tous)")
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

    # --- sains d'entraînement (dépôts d'entraînement du JEPA) + calibration disjointe
    tset = CommitSet(args.train_ds)
    pool = rng.sample(tset.items, min(args.normals + args.calib, len(tset.items)))
    t_items, c_items = pool[:args.normals], pool[args.normals:]
    normal = list(feats_of(tset, t_items, mw=16).values())
    calib = list(feats_of(tset, c_items).values())  # pour la fusion (rangs)
    print(f"sains : {len(normal)} entraînement, {len(calib)} calibration", flush=True)

    # --- VIC + témoins de chaque dépôt étiqueté, découpage temporel par dépôt
    all_labels = json.loads(args.labels.read_text(encoding="utf-8"))
    lset = CommitSet(args.labels_ds)
    lfeats = feats_of(lset)
    by_sha = {}
    for it in lfeats:
        repo, smp = lset.sample(it)
        by_sha[smp["sha"]] = (it, smp["date"], repo["name"])
    anomal = {}            # dépôt -> commits VIC d'entraînement
    normal_ctrl = []       # témoins d'entraînement (tous dépôts)
    test = []              # (dépôt, étiquette, features, taille)

    def n_windows(sha):  # taille réelle (sans plafond de fenêtres)
        a, b = lset.sample(by_sha[sha][0])[1]["win_slice"]
        return float(b - a)
    for name, lab in all_labels.items():
        if name == "real" or (args.label_repos and name not in args.label_repos):
            continue
        ctrl_of = lab["control"]
        vics = sorted((v["sha"] for v in lab["vic"] if v["sha"] in by_sha),
                      key=lambda s: by_sha[s][1])
        if not vics:
            continue
        cut = int(len(vics) * (1 - args.test_frac))
        tr, te = vics[:cut], vics[cut:]
        anomal[name] = [lfeats[by_sha[s][0]] for s in tr]
        normal_ctrl += [lfeats[by_sha[c][0]] for s in tr for c in ctrl_of.get(s, [])
                        if c in by_sha]
        test += [(name, 1, lfeats[by_sha[s][0]], n_windows(s)) for s in te]
        test += [(name, 0, lfeats[by_sha[c][0]], n_windows(c))
                 for s in te for c in ctrl_of.get(s, []) if c in by_sha]
        n_pos = len(te)
        n_neg = sum(1 for t in test if t[0] == name and t[1] == 0)
        print(f"VIC {name} : {len(tr)} entraînement, {n_pos} test (témoins test : {n_neg})",
              flush=True)
    normal_tr = normal + normal_ctrl
    test_pos = [t for t in test if t[1] == 1]
    test_neg = [t for t in test if t[1] == 0]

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
        res = {"vic_auc": auc([score(t[2]) for t in test_pos], [score(t[2]) for t in test_neg]),
               "synth_auc": auc([score(f) for f in inj_mal], [score(f) for f in vfeats])}
        if "curl_curl" in anomal:
            res["vic_auc_curl"] = auc([score(t[2]) for t in test_pos if t[0] == "curl_curl"],
                                      [score(t[2]) for t in test_neg if t[0] == "curl_curl"])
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

    jepa_cal = calibrated(jepa_raw, calib)
    # Méthodes : nom -> une fonction de score par graine
    methods = {"JEPA brut": [jepa_raw]}
    sad_sets = {"SAD (curl seul)": anomal.get("curl_curl", [])} if "curl_curl" in anomal else {}
    if len(anomal) > 1 or "curl_curl" not in anomal:
        sad_sets["SAD (tous dépôts)"] = [f for fs in anomal.values() for f in fs]
    for name, an in sad_sets.items():
        heads = [train_sad(normal_tr, an, device, steps=args.steps, eta=args.eta,
                           seed=seed).cpu() for seed in range(args.seeds)]
        methods[name] = [lambda f, h=h: commit_score(h, f) for h in heads]
        # Fusion : somme des surprises calibrées (Fisher), JEPA brut + SAD
        cal = [calibrated(fn, calib) for fn in methods[name]]
        methods[f"fusion JEPA + {name}"] = [lambda f, c=c: c(f) + jepa_cal(f) for c in cal]
        print(f"{name} : entraîné ({len(an)} VIC)", flush=True)

    report = {}
    vic_pos = {"taille": [t[3] for t in test_pos]}
    vic_neg = {"taille": [t[3] for t in test_neg]}
    for name, fns in methods.items():
        runs = [evaluate(fn) for fn in fns]
        seed_ranks = [to_ranks([fn(t[2]) for t in test_pos + test_neg]) for fn in fns]
        agg = {k: sum(r[k] for r in runs) / len(runs) for k in runs[0]
               if k.startswith(("vic_auc", "synth_auc"))}
        for k in runs[0]:
            if k not in agg:
                agg[k] = " | ".join(r[k] for r in runs)
        report[name] = agg
        mean = [sum(c) / len(c) for c in zip(*seed_ranks)]  # ensemble des graines
        vic_pos[name], vic_neg[name] = mean[:len(test_pos)], mean[len(test_pos):]

    ci = bootstrap_auc(vic_pos, vic_neg, ref="taille")
    ci_j = bootstrap_auc(vic_pos, vic_neg, ref="JEPA brut")  # mêmes tirages (graine 0)
    ci_json = {m: list(v) + list(ci_j[m][3:]) for m, v in ci.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps({**report, "IC VIC": ci_json}, indent=1, ensure_ascii=False),
        encoding="utf-8")
    has_curl = "vic_auc_curl" in report["JEPA brut"]
    print("\nAUC : VIC test (tous dépôts)" + (" | VIC test curl" if has_curl else "")
          + " | backdoors synthétiques vs sains")
    for name, r in report.items():
        curl = f" | {r['vic_auc_curl']:.3f}" if has_curl else ""
        print(f"  {name:36} {r['vic_auc']:.3f}{curl} | {r['synth_auc']:.3f}")
    print(f"\nVIC test ({len(test_pos)} vs {len(test_neg)}), graines moyennées, IC 95 % :")
    print(f"  {'méthode':36} {'AUC':>6} {'IC':>15} {'écart vs taille':>18} "
          f"{'écart vs JEPA brut':>20}")
    for m, (a, lo, hi, dlo, dhi) in ci.items():
        jlo, jhi = ci_j[m][3:]
        print(f"  {m:36} {a:6.3f}  [{lo:.3f}, {hi:.3f}]  [{dlo:+.3f}, {dhi:+.3f}]"
              f"    [{jlo:+.3f}, {jhi:+.3f}]")
    keys = [k for k in report["JEPA brut"] if ":" in k]
    if keys:
        print("\nRang des vraies backdoors (1 = le plus suspect ; une valeur par graine)")
        for k in keys:
            print(f"  {k}")
            for name, r in report.items():
                print(f"    {name:36} {r[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

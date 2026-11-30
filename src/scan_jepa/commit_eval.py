"""Étape 8b-éval : le JEPA de contexte détecte-t-il mieux que PatchCore ?

    python -m scan_jepa.commit_eval --ckpt runs/cjepa/best.pt --out runs/cjepa_eval

Mêmes commits, mêmes backdoors injectées (dépôts de validation, jamais vus à
l'entraînement), même protocole que triage_eval :
  - commits sains réels : moitié ancienne = calibration, moitié récente = évaluation ;
  - seuils fixés pour détecter 80 / 90 / 95 % des cas malveillants injectés ;
  - on compte la part de commits sains récents qui dépassent le seuil (fausses
    alertes), par taille de commit.

Scores comparés (tous : maximum sur les fenêtres ajoutées du commit) :
  - pc     : PatchCore, distance au plus proche voisin dans le dépôt parent
             (« ce code existe-t-il déjà quelque part ici ? ») ;
  - jepa   : distance à la meilleure prédiction du JEPA, contexte complet
             (« ce code était-il attendu À CET ENDROIT ? ») ;
  - jlocal : idem, pyramide limitée au niveau 0 (voisinage du nœud) ;
  - combo  : max des rangs calibrés de pc et jepa (alerte si l'un des canaux
             est anormal).
Chaque score existe en version brute (raw) et calibrée par la taille (size).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

from .commit_dataset import Snapshot, commit_windows, sample_fields
from .commit_jepa import CommitSet, PYRAMID, distances, to_device
from .history import load_text_store
from .triage_eval import (
    add_scores, null_distributions, report, score_history, score_injected, size_nulls,
    split_by_time, touched,
)

SCORERS = ("pc", "jepa", "jlocal")


def _key(repo: str, ident: str) -> tuple[str, str]:
    """SHA Git abrégé à 12 caractères (comme triage_eval) ; nom de cas intact."""
    return repo, ident[:12] if len(ident) == 40 else ident


# --------------------------------------------------------------------------- injectés

def build_injected(cases_dir: Path, out_dir: Path, embedder, seed: int = 0) -> dict:
    """Cas injectés → exemples au format 8a (contexte = dépôt propre)."""
    rng = random.Random(seed)
    stats = {}
    for repo_dir in sorted(p for p in cases_dir.iterdir() if (p / "cases.json").exists()):
        dest = out_dir / repo_dir.name
        if (dest / "samples.pt").exists():
            stats[repo_dir.name] = "déjà construit"
            continue
        dest.mkdir(parents=True, exist_ok=True)
        clean = torch.load(repo_dir / "clean.pt", weights_only=False)  # produit par inject.py
        texts = json.loads((repo_dir / "clean_texts.json").read_text(encoding="utf-8"))
        embedder.max_tokens = 512
        snap = Snapshot(clean, texts, embedder)
        snap.save(dest / "snap_clean.pt")
        metas = json.loads((repo_dir / "cases.json").read_text(encoding="utf-8"))
        samples, win_emb, start = [], [], 0
        for meta in metas:
            case = torch.load(repo_dir / f"{meta['case']}.pt", weights_only=False)
            anchors, wins = commit_windows(case["texts"], snap, rng)
            if not anchors or not wins:
                continue
            embedder.max_tokens = 256
            win_emb.append(embedder.embed([w for w, _, _ in wins]).to(torch.float16))
            samples.append({"sha": meta["case"], "date": "", "snapshot": "clean",
                            "message": "", "informative": False, "msg_index": 0,
                            "case": meta["case"], "template": meta["template"],
                            "malicious": meta["malicious"], "target": meta["target"],
                            **sample_fields(snap, anchors, wins, start)})
            start += len(wins)
        torch.save({"samples": samples, "windows": torch.cat(win_emb),
                    "messages": torch.zeros(1, 768, dtype=torch.float16),
                    "repo": repo_dir.name}, dest / "samples.pt")
        stats[repo_dir.name] = f"{len(samples)}/{len(metas)} cas"
    return stats


# --------------------------------------------------------------------------- scores JEPA

@torch.no_grad()
def message_pool(cset: CommitSet) -> dict[str, list[torch.Tensor]]:
    """Messages informatifs réels de chaque dépôt (pour habiller les cas injectés)."""
    pool = defaultdict(list)
    for item in cset.items:
        m = cset.message(item)
        if m is not None:
            pool[cset.sample(item)[0]["name"]].append(m)
    return pool


def jepa_scores(model, cset: CommitSet, max_nodes: int, device, batch_size: int = 8,
                centers: torch.Tensor | None = None, head=None,
                pool: dict | None = None, swap: bool = False, seed: int = 0):
    """{(dépôt, sha): {score: [valeur par fenêtre]}}.

    jepa   : distance à la meilleure hypothèse (contexte complet) ;
    jlocal : idem, pyramide limitée au niveau 0 ;
    jrel   : jepa moins la distance à la référence sans contexte (k-means) :
             la part de surprise due AU CONTEXTE (piste B, variante 1) ;
    jz     : écart en sigmas à l'erreur attendue ici (piste B, variante 2) ;
    jint   : (modèle à intention) distance AVEC le message moins distance SANS :
             positif si le message rend le code moins attendu (piste A, 8c).

    pool : messages tirés au hasard dans le dépôt (cas injectés, sans message) ;
    swap : chaque commit reçoit le message d'un autre commit du même dépôt."""
    from .commit_norm import zscore
    model.eval()
    rng = random.Random(seed)
    items = sorted(cset.items, key=lambda it: (it[0], cset.sample(it)[1]["snapshot"]))
    own = message_pool(cset) if swap else None
    out = defaultdict(lambda: defaultdict(list))
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        msgs = None
        if pool is not None or swap:
            src = own if swap else pool
            msgs = []
            for it in chunk:
                cands = src.get(cset.sample(it)[0]["name"], [])
                mine = cset.message(it)
                cands = [m for m in cands if mine is None or not torch.equal(m, mine)]
                msgs.append(rng.choice(cands) if cands else None)
        b = to_device(cset.batch(chunk, max_nodes, messages=msgs), device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            full, feat = model(b, return_feat=True)
            local = model(b, torch.zeros_like(b["scale"]))
            nomsg = model(b, use_intent=False) if model.intent else None
        d = distances(full, b["target"]).min(1).values
        cols = {"jepa": d, "jlocal": distances(local, b["target"]).min(1).values}
        if nomsg is not None:
            # Sans message disponible, l'écart d'intention vaut 0 (aucune information)
            cols["jint"] = d - distances(nomsg, b["target"]).min(1).values
        if centers is not None:
            base = distances(centers.to(device)[b["scale"]], b["target"]).min(1).values
            cols["jrel"] = d - base
        if head is not None:
            cols["jz"] = zscore(d, *head(feat))
        cols = {k: v.float().tolist() for k, v in cols.items()}
        for w, (item, _) in enumerate(b["ref"]):
            repo, smp = cset.sample(item)
            key = _key(repo["name"], smp["sha"])
            for k, v in cols.items():
                out[key][k].append(round(v[w], 5))
    return {k: dict(v) for k, v in out.items()}


def merge_rows(pc_rows: list[dict], jscores: dict, key_field: str) -> list[dict]:
    """Ne garde que les commits notés par les deux méthodes ; une ligne par score."""
    rows = []
    for r in pc_rows:
        key = _key(r["repo"], r[key_field])
        if key not in jscores or not r["dists"]:
            continue
        rows.append({**r, "pc": r["dists"], **jscores[key]})
    return rows


def score_columns(calib: list[dict], evals: list[dict], injected: list[dict],
                  scorers=SCORERS) -> None:
    """Pour chaque méthode : score brut et calibré par la taille (rangs parmi les
    commits sains anciens de même taille). Puis les combinés avec PatchCore."""
    for name in scorers:
        def view(rows):
            return [{**r, "dists": r[name]} for r in rows]
        c, e, j = view(calib), view(evals), view(injected)
        nulls, snulls = null_distributions(c), size_nulls(c)
        add_scores(e, nulls, snulls)
        add_scores(j, nulls, snulls)
        for src, dst in ((e, evals), (j, injected)):
            for a, b in zip(src, dst):
                b[f"{name}_raw"], b[f"{name}_size"] = a["raw"], a["size"]
    for r in evals + injected:
        r["combo_size"] = max(r["pc_size"], r["jepa_size"])
        for name in scorers:
            if name not in ("pc", "jepa", "jlocal"):
                r[f"combo_{name}_size"] = max(r["pc_size"], r[f"{name}_size"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="JEPA de contexte vs PatchCore (étape 8b)")
    p.add_argument("--ckpt", type=Path, default=Path("runs/cjepa/best.pt"))
    p.add_argument("--history", type=Path, default=Path("data/history_val"))
    p.add_argument("--val-ds", type=Path, default=Path("data/commit_ds/val"))
    p.add_argument("--injected", type=Path, default=Path("data/injected"))
    p.add_argument("--injected-ds", type=Path, default=Path("data/commit_ds/injected"))
    p.add_argument("--out", type=Path, default=Path("runs/cjepa_eval"))
    p.add_argument("--err-head", type=Path, default=None,
                   help="tête d'erreur attendue (commit_norm) ; par défaut à côté du ckpt")
    args = p.parse_args(argv)
    # Console Windows (cp1252) : on force l'UTF-8 pour les accents et les flèches
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from .code_embed import CodeEmbedder

    embedder = CodeEmbedder(cache_dir=Path("data/embed_cache/unixcoder-base"), batch_size=64)
    print("injectés → exemples :", build_injected(args.injected, args.injected_ds, embedder),
          flush=True)

    class CodeRepr:  # mêmes réglages que patchcore / triage_eval (cache partagé)
        def embed(self, texts):
            embedder.max_tokens = 256
            return embedder.embed(texts)

    pc_hist = score_history(args.history, CodeRepr())
    pc_inj = score_injected(args.injected, CodeRepr())
    embedder.cache.flush()
    print(f"PatchCore : {len(pc_hist)} commits, {len(pc_inj)} injectés", flush=True)

    from .commit_norm import ErrorHead, load_model
    model, ckpt = load_model(args.ckpt, device)
    max_nodes = 2 ** ckpt["config"]["max_log2"]
    head = None
    head_path = args.err_head or args.ckpt.parent / "err_head.pt"
    if head_path.exists():
        h = torch.load(head_path, weights_only=True)
        head = ErrorHead(h["hidden"]).to(device)
        head.load_state_dict(h["head"])
        head.eval()
    kw = {"centers": ckpt.get("centers"), "head": head}
    vset = CommitSet(args.val_ds)
    j_hist = jepa_scores(model, vset, max_nodes, device, **kw)
    # Cas injectés : un vrai message du dépôt, tiré au hasard (attaquant qui se
    # fond dans la masse) ; sans effet pour un modèle sans intention
    pool = message_pool(vset) if model.intent else None
    j_inj = jepa_scores(model, CommitSet(args.injected_ds), max_nodes, device, pool=pool, **kw)

    hist = merge_rows(pc_hist, j_hist, "sha")
    inj = merge_rows(pc_inj, j_inj, "case")
    calib, evals = split_by_time(hist)
    swap_report = None
    if model.intent:
        # Test d'échange : mêmes commits sains, message d'un autre commit du dépôt.
        # Le canal d'intention doit donner un score plus élevé au message échangé.
        j_swap = jepa_scores(model, vset, max_nodes, device, swap=True, **kw)
        own, swapped = [], []
        for r in evals:
            key = _key(r["repo"], r["sha"])
            if key in j_swap and any(v != 0 for v in r["jint"]):
                own.append(r["jint"])
                swapped.append(j_swap[key]["jint"])
        swap_report = {"n": len(own)}
        for agg, f in (("max", max), ("moyenne", lambda v: sum(v) / len(v))):
            a, b = [f(v) for v in swapped], [f(v) for v in own]
            swap_report[agg] = sum((x > y) + 0.5 * (x == y) for x in a for y in b) / max(
                1, len(a) * len(b))
            swap_report[f"{agg}_paires"] = sum(x > y for x, y in zip(a, b)) / max(1, len(a))
    scorers = [s for s in ("pc", "jepa", "jlocal", "jrel", "jz", "jint") if s in hist[0]]
    score_columns(calib, evals, inj, scorers)
    extra = [s for s in scorers if s not in ("pc", "jepa", "jlocal")]
    cols = ("pc_raw", "pc_size", "jepa_size", *[f"{s}_size" for s in extra], "combo_size",
            *[f"combo_{s}_size" for s in extra])
    rep = report(evals, inj, cols=cols)

    # AUC malveillant vs anodin injecté, et malveillant vs commits sains récents
    def auc(pos, neg):
        if not pos or not neg:
            return float("nan")
        return sum((x > y) + 0.5 * (x == y) for x in pos for y in neg) / (len(pos) * len(neg))
    rep["auc"] = {}
    for c in cols:
        mal = [r[c] for r in inj if r["malicious"]]
        rep["auc"][c] = {"vs_anodins": auc(mal, [r[c] for r in inj if not r["malicious"]]),
                         "vs_reels": auc(mal, [r[c] for r in evals])}
    by_t = defaultdict(list)
    for r in inj:
        by_t[r["template"]].append(r)
    tcols = ("pc_size", "jepa_size", *[f"{s}_size" for s in extra])
    rep["templates"] = {t: {c: sum(x[c] for x in rs) / len(rs) for c in tcols}
                        for t, rs in sorted(by_t.items())}
    rep["counts"] = {"calibration": len(calib), "evaluation": len(evals),
                     "injected": len(inj), "malicious": sum(r["malicious"] for r in inj),
                     "pyramid": list(PYRAMID), "ckpt_step": ckpt["step"]}
    if swap_report is not None:
        rep["swap"] = swap_report

    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("commits.json", evals), ("injected.json", inj), ("report.json", rep)):
        (args.out / name).write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str),
                                     encoding="utf-8")
    print(json.dumps(rep["counts"]), flush=True)
    if swap_report is not None:
        print("\nTest d'échange de messages (commits sains récents, AUC échangé > le sien) :",
              json.dumps(swap_report))
    print("\nAUC (malveillants vs anodins injectés | vs commits réels récents)")
    for c in cols:
        print(f"  {c:16} {rep['auc'][c]['vs_anodins']:.3f} | {rep['auc'][c]['vs_reels']:.3f}")
    print("\nFausses alertes à 90 % de détection (commits sains récents)")
    print(f"{'groupe':24} {'n':>4}" + "".join(f" {c[:15]:>15}" for c in cols))
    for g, s in rep["groups"].items():
        if g.startswith("dépôt"):
            continue
        print(f"{g[:24]:24} {s['n']:>4}" + "".join(f" {s[c + '@90']:>15.1%}" for c in cols))
    print("\nRang calibré moyen par modèle de backdoor : " + " | ".join(tcols))
    for t, v in rep["templates"].items():
        print(f"  {t:18} " + " | ".join(f"{x:.2f}" for x in v.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

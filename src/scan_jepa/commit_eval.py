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
import math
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


def _kind(path: str) -> str:
    """Famille grossière d'un fichier : workflow CI, build, script, ou extension."""
    low = path.lower()
    if low.startswith(".github/") or low.endswith((".yml", ".yaml")):
        return "ci"
    name = low.rsplit("/", 1)[-1]
    if name.startswith(("makefile", "cmakelists")) or name in ("build.rs", "configure.ac"):
        return "build"
    return name.rsplit(".", 1)[-1] if "." in name else "other"


def file_message_pool(cset: CommitSet, history_dir: Path) -> dict:
    """Messages informatifs réels indexés par fichier touché, dossier et famille.

    Sert à habiller une backdoor injectée comme le ferait un attaquant réaliste :
    il reprend le style d'un vrai commit qui a touché la même zone."""
    files_of = {}
    for repo in {cset.sample(it)[0]["name"] for it in cset.items}:
        path = history_dir / repo / "commits.jsonl"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                # Entrées [statut, chemin(, nouveau chemin)] : on garde le chemin final
                files_of[(repo, rec["sha"])] = [f[-1] if isinstance(f, list) else f
                                                for f in rec.get("files", [])]
    idx = {"file": defaultdict(list), "dir": defaultdict(list), "kind": defaultdict(list),
           "repo": defaultdict(list)}
    for it in cset.items:
        m = cset.message(it)
        if m is None:
            continue
        repo, smp = cset.sample(it)
        name = repo["name"]
        idx["repo"][name].append(m)
        files = files_of.get((name, smp["sha"]), [])
        for key, val in (("file", files), ("dir", {f.rsplit("/", 1)[0] if "/" in f else "."
                                                    for f in files}),
                         ("kind", {_kind(f) for f in files})):
            for v in set(val):
                idx[key][(name, v)].append(m)
    return idx


def attacker_candidates(idx: dict, repo: str, edited: list[str]) -> tuple[str, list]:
    """Messages plausibles pour un commit qui touche `edited` : même fichier, sinon
    même dossier, sinon même famille de fichier, sinon n'importe lequel du dépôt."""
    for level, keys in (("file", edited),
                        ("dir", [f.rsplit("/", 1)[0] if "/" in f else "." for f in edited]),
                        ("kind", [_kind(f) for f in edited])):
        cands = [m for k in keys for m in idx[level].get((repo, k), [])]
        if cands:
            return level, cands
    return "repo", list(idx["repo"].get(repo, []))


def jepa_scores(model, cset: CommitSet, max_nodes: int, device, batch_size: int = 8,
                centers: torch.Tensor | None = None, head=None,
                pool: dict | None = None, swap: bool = False, seed: int = 0,
                candidates=None, adaptive: int = 1):
    """{(dépôt, sha): {score: [valeur par fenêtre]}}.

    jepa   : distance à la meilleure hypothèse (contexte complet) ;
    jlocal : idem, pyramide limitée au niveau 0 ;
    jrel   : jepa moins la distance à la référence sans contexte (k-means) :
             la part de surprise due AU CONTEXTE (piste B, variante 1) ;
    jz     : écart en sigmas à l'erreur attendue ici (piste B, variante 2) ;
    jint   : (modèle à intention) distance AVEC le message moins distance SANS :
             positif si le message rend le code moins attendu (piste A, 8c).

    pool : messages tirés au hasard dans le dépôt (cas injectés, sans message) ;
    swap : chaque commit reçoit le message d'un autre commit du même dépôt ;
    candidates(item) → liste de messages plausibles (attaquant réaliste) ;
    adaptive : nombre de messages essayés par l'attaquant, qui garde celui dont le
               jint moyen est le plus bas (attaquant qui a accès au modèle)."""
    model.eval()
    rng = random.Random(seed)
    items = sorted(cset.items, key=lambda it: (it[0], cset.sample(it)[1]["snapshot"]))
    if candidates is None:
        own = message_pool(cset) if swap else None

        def pick(it, r):
            if pool is None and not swap:
                return False  # garder le message du commit
            src = own if swap else pool
            mine = cset.message(it)
            cands = [m for m in src.get(cset.sample(it)[0]["name"], [])
                     if mine is None or not torch.equal(m, mine)]
            return rng.choice(cands) if cands else None
        return _score_pass(model, cset, items, max_nodes, device, batch_size, centers,
                           head, pick, 0)
    # Attaquant : une liste mélangée de candidats par cas, on en essaie `adaptive`
    order = {}
    for it in items:
        cands = list(candidates(it))
        rng.shuffle(cands)
        order[it] = cands
    best = None
    for r in range(max(1, adaptive)):
        def pick(it, r):
            c = order[it]
            return c[r % len(c)] if c else None
        res = _score_pass(model, cset, items, max_nodes, device, batch_size, centers,
                          head, pick, r)
        if best is None:
            best = res
            continue
        for k, v in res.items():
            if "jint" in v and sum(v["jint"]) < sum(best[k]["jint"]):
                best[k] = v
    return best


class Ensemble(list):
    """Plusieurs JEPA (graines différentes) notés ensemble : distances moyennées."""

    @property
    def intent(self) -> bool:
        return all(m.intent for m in self)

    def eval(self):
        for m in self:
            m.eval()
        return self


def _score_pass(model, cset, items, max_nodes, device, batch_size, centers, head, pick,
                r) -> dict:
    """Un passage de notation ; pick(item, r) → message (Tensor), None (pas de
    message) ou False (message propre du commit)."""
    from .commit_norm import zscore
    out = defaultdict(lambda: defaultdict(list))
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        msgs = [pick(it, r) for it in chunk]
        msgs = None if all(m is False for m in msgs) else [
            cset.message(it) if m is False else m for it, m in zip(chunk, msgs)]
        b = to_device(cset.batch(chunk, max_nodes, messages=msgs), device)
        members = list(model) if isinstance(model, Ensemble) else [model]
        acc = defaultdict(list)
        for m in members:
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                full, feat = m(b, return_feat=True)
                local = m(b, torch.zeros_like(b["scale"]))
                nomsg = m(b, use_intent=False) if m.intent else None
            acc["jepa"].append(distances(full, b["target"]).min(1).values.float())
            acc["jlocal"].append(distances(local, b["target"]).min(1).values.float())
            if nomsg is not None:
                acc["jnm"].append(distances(nomsg, b["target"]).min(1).values.float())
        # Ensemble : moyenne des distances des modèles (comme moyenner les cartes de
        # plusieurs réseaux de segmentation pour lisser leur bruit propre)
        cols = {k: torch.stack(v).mean(0) for k, v in acc.items()}
        d = cols["jepa"]
        if "jnm" in cols:
            # Sans message disponible, l'écart d'intention vaut 0 (aucune information).
            # jnm : surprise du contenu SANS message, sur laquelle le message choisi
            # par l'attaquant n'a aucune prise
            cols["jint"] = d - cols["jnm"]
        if centers is not None:
            base = distances(centers.to(device)[b["scale"]], b["target"]).min(1).values
            cols["jrel"] = d - base
        if head is not None and len(members) == 1:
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
    extra = [n for n in scorers if n not in ("pc", "jepa", "jlocal")]
    for r in evals + injected:
        r["combo_size"] = max(r["pc_size"], r["jepa_size"])
        r["fis_jepa"] = fisher(r["pc_size"], r["jepa_size"])
        for name in extra:
            r[f"combo_{name}_size"] = max(r["pc_size"], r[f"{name}_size"])
            r[f"fis_{name}"] = fisher(r["pc_size"], r[f"{name}_size"])
        if "jintm" in scorers:
            r["fis_all"] = fisher(r["pc_size"], r["jepa_size"], r["jintm_size"])
        if "jintm" in scorers and "jnm" in scorers:
            # Score final déclaré à l'avance : l'attaquant ne contrôle que jintm
            r["fis_robust"] = fisher(r["pc_size"], r["jnm_size"], r["jintm_size"])


def fisher(*ranks: float) -> float:
    """Fusion de Fisher : somme des -log p, avec p = 1 - rang calibré.
    Contrairement au max, deux indices modérés peuvent s'additionner, et une seule
    méthode bruyante ne suffit pas à déclencher l'alerte (comme moyenner deux cartes
    d'anomalie en log plutôt que prendre leur maximum pixel à pixel)."""
    return sum(-math.log(max(1.0 - p, 1e-3)) for p in ranks)


def add_mean_channel(rows: list[dict], name: str = "jint") -> None:
    """Canal « {name}m » : moyenne par commit au lieu du max par fenêtre (le test
    d'échange montre que l'intention s'agrège mieux en moyenne : AUC 0.81 vs 0.69)."""
    for r in rows:
        if name in r and r[name]:
            r[name + "m"] = [sum(r[name]) / len(r[name])]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="JEPA de contexte vs PatchCore (étape 8b)")
    p.add_argument("--ckpt", type=Path, nargs="+", default=[Path("runs/cjepa/best.pt")],
                   help="un ou plusieurs checkpoints (plusieurs = ensemble moyenné)")
    p.add_argument("--history", type=Path, default=Path("data/history_val"))
    p.add_argument("--val-ds", type=Path, default=Path("data/commit_ds/val"))
    p.add_argument("--injected", type=Path, default=Path("data/injected"))
    p.add_argument("--injected-ds", type=Path, default=Path("data/commit_ds/injected"))
    p.add_argument("--out", type=Path, default=Path("runs/cjepa_eval"))
    p.add_argument("--err-head", type=Path, default=None,
                   help="tête d'erreur attendue (commit_norm) ; par défaut à côté du ckpt")
    p.add_argument("--adaptive", type=int, default=8,
                   help="messages essayés par l'attaquant adaptatif (modèle à intention)")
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
    loaded = [load_model(c, device) for c in args.ckpt]
    ckpt = loaded[0][1]
    model = loaded[0][0] if len(loaded) == 1 else Ensemble(m for m, _ in loaded)
    max_nodes = 2 ** ckpt["config"]["max_log2"]
    head = None
    head_path = args.err_head or args.ckpt[0].parent / "err_head.pt"
    if len(loaded) == 1 and head_path.exists():
        h = torch.load(head_path, weights_only=True)
        head = ErrorHead(h["hidden"]).to(device)
        head.load_state_dict(h["head"])
        head.eval()
    kw = {"centers": ckpt.get("centers"), "head": head}
    vset = CommitSet(args.val_ds)
    j_hist = jepa_scores(model, vset, max_nodes, device, **kw)
    iset = CommitSet(args.injected_ds)
    attackers = {"aléatoire": None}
    if model.intent:
        # Cas injectés habillés d'un vrai message du dépôt :
        #  - aléatoire : n'importe quel message (attaquant maladroit) ;
        #  - réaliste  : message d'un commit qui a touché le même fichier (sinon même
        #                dossier / même famille) ;
        #  - adaptatif : l'attaquant essaie N messages réalistes et garde le moins suspect.
        idx = file_message_pool(vset, args.history)
        edited = {}
        for repo_dir in args.injected.iterdir():
            if (repo_dir / "cases.json").exists():
                for meta in json.loads((repo_dir / "cases.json").read_text(encoding="utf-8")):
                    edited[(repo_dir.name, meta["case"])] = meta["edited"]
        levels = defaultdict(int)

        def cands(it):
            repo, smp = iset.sample(it)
            level, c = attacker_candidates(idx, repo["name"],
                                           edited.get((repo["name"], smp["case"]), []))
            levels[level] += 1
            return c
        j_inj = {"aléatoire": jepa_scores(model, iset, max_nodes, device,
                                          pool=message_pool(vset), **kw),
                 "réaliste": jepa_scores(model, iset, max_nodes, device, candidates=cands,
                                         **kw)}
        print("attaquant réaliste, origine des messages :", dict(levels), flush=True)
        j_inj[f"adaptatif{args.adaptive}"] = jepa_scores(
            model, iset, max_nodes, device, candidates=cands, adaptive=args.adaptive, **kw)
        attackers = {k: v for k, v in j_inj.items()}
    else:
        attackers = {"aléatoire": jepa_scores(model, iset, max_nodes, device, **kw)}
    main_attacker = "réaliste" if "réaliste" in attackers else "aléatoire"

    hist = merge_rows(pc_hist, j_hist, "sha")
    inj = merge_rows(pc_inj, attackers[main_attacker], "case")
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
    add_mean_channel(hist)
    add_mean_channel(inj)
    scorers = [s for s in ("pc", "jepa", "jlocal", "jrel", "jz", "jint", "jintm", "jnm")
               if s in hist[0]]
    score_columns(calib, evals, inj, scorers)
    extra = [s for s in scorers if s not in ("pc", "jepa", "jlocal")]
    cols = ("pc_raw", "pc_size", "jepa_size", *[f"{s}_size" for s in extra], "combo_size",
            *[f"combo_{s}_size" for s in extra], "fis_jepa", *[f"fis_{s}" for s in extra],
            *(("fis_all", "fis_robust") if "jnm" in scorers else ()))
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
    # Robustesse au message de l'attaquant : mêmes seuils recalculés pour chacun
    rep["attackers"] = {}
    for name, js in attackers.items():
        a_inj = merge_rows(pc_inj, js, "case")
        add_mean_channel(a_inj)
        score_columns(calib, evals, a_inj, scorers)
        g = report(evals, a_inj, cols=cols)["groups"]
        rep["attackers"][name] = {
            grp: {c: g[grp][c + "@90"] for c in cols if c + "@90" in g[grp]}
            for grp in g if not grp.startswith("dépôt")}
        # Intervalles de confiance (bootstrap apparié sur commits sains et backdoors)
        bcols = [c for c in ("pc_size", "combo_size", "combo_jint_size", "fis_jepa",
                             "fis_jintm", "fis_all", "fis_robust") if c in cols]
        rep["attackers"][name]["bootstrap"] = bootstrap_fp(evals, a_inj, bcols, n=1000)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"injected_{name}.json").write_text(
            json.dumps(a_inj, ensure_ascii=False, default=str), encoding="utf-8")
    # Remet les colonnes de l'attaquant principal (les commits sains sont partagés)
    score_columns(calib, evals, inj, scorers)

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
    if len(rep["attackers"]) > 1:
        show = [c for c in ("pc_raw", "combo_size", "combo_jint_size", "combo_jintm_size",
                            "fis_jepa", "fis_jintm", "fis_all", "combo_jnm_size",
                            "fis_jnm", "fis_robust") if c in cols]
        print(f"\nFP@90 selon le message de l'attaquant (principal : {main_attacker})")
        print(f"{'attaquant / groupe':34}" + "".join(f" {c[:15]:>15}" for c in show))
        for name, gs in rep["attackers"].items():
            for g, s in gs.items():
                if g in ("code", "anodins injectés", "bootstrap"):
                    continue
                print(f"{(name + ' / ' + g)[:34]:34}" + "".join(
                    f" {s.get(c, float('nan')):>15.1%}" for c in show))
        print("\nIC 95 % (bootstrap) : FP@90 et différence avec pc_raw")
        for name, gs in rep["attackers"].items():
            for c, v in gs["bootstrap"].items():
                print(f"  {name:12} {c:16} {v['fp']:6.1%} [{v['ic95'][0]:.1%}, "
                      f"{v['ic95'][1]:.1%}]  diff [{v['diff_ic95'][0]:+.1%}, "
                      f"{v['diff_ic95'][1]:+.1%}]")
    return 0



def bootstrap_fp(evals: list[dict], injected: list[dict], cols, ref: str = "pc_raw",
                 recall: float = 0.9, n: int = 2000, seed: int = 0) -> dict:
    """Intervalle de confiance à 95 % des fausses alertes à `recall` de détection,
    et de leur différence avec `ref` (mêmes tirages pour toutes les colonnes :
    comparaison appariée). On rééchantillonne à la fois les commits sains et les
    backdoors, puisque le seuil dépend des backdoors."""
    from .triage_eval import thresholds
    rng = random.Random(seed)
    mal = [r for r in injected if r["malicious"]]

    def fp(ev, ml, c):
        th = thresholds(ml, c, (recall,))[recall]
        return sum(r[c] >= th for r in ev) / len(ev)
    draws = defaultdict(list)
    for _ in range(n):
        ev = [rng.choice(evals) for _ in evals]
        ml = [rng.choice(mal) for _ in mal]
        base = fp(ev, ml, ref)
        for c in cols:
            v = fp(ev, ml, c)
            draws[c].append(v)
            draws[c + "-" + ref].append(v - base)

    def ci(v):
        v = sorted(v)
        return [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]
    return {c: {"fp": fp(evals, mal, c), "ic95": ci(draws[c]),
                "diff_ic95": ci(draws[c + "-" + ref])} for c in cols}


if __name__ == "__main__":
    raise SystemExit(main())

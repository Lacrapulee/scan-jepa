"""Étape 7 : évaluation sur les cas injectés.

    python -m scan_jepa.evaluate data/injected --ckpt runs/nuit1/best.pt --out runs/eval_best

Pour chaque cas (un « commit simulé »), on masque les nœuds touchés, le modèle
les prédit depuis leur contexte, et on compare à leur embedding réel. Le score
d'un nœud est son erreur normalisée (z-score) par rapport aux erreurs typiques
des nœuds du même type dans le dépôt propre ; le score du commit est le max.

Trois scoreurs sont comparés :
  jepa     : le modèle entraîné ;
  random   : même architecture, poids aléatoires (ce que donne l'architecture seule) ;
  featdist : heuristique sans apprentissage : de combien les features ont bougé
             (un nœud nouveau : distance au nœud existant le plus proche).

Métriques :
  AUC malveillant vs anodin (score de commit), globale et par cible ;
  rang : percentile du meilleur nœud touché parmi TOUS les nœuds du dépôt
  modifié (le tri humain : « est-il dans le top 1 % à relire ? »).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch

from .features import NODE_TYPES, feature_dim
from .jepa import GraphJEPA, auc, sample_block_mask
from .train import GraphItem


def load_model(ckpt_path: Path | None, config: dict, device, seed: int = 0) -> GraphJEPA:
    torch.manual_seed(seed)
    edge_types = [tuple(e) for e in config["edge_types"]]
    in_dims = {t: feature_dim(t) for t in NODE_TYPES}
    model = GraphJEPA(in_dims, edge_types, config["hidden"], config["layers"]).to(device)
    if ckpt_path is not None:
        model.load_state_dict(torch.load(ckpt_path, weights_only=False)["model"])
    return model.eval()


def _full_mask(g: GraphItem, idx: dict[str, list[int]] | None = None) -> dict[str, torch.Tensor]:
    out = {}
    for t, n in g.num_nodes.items():
        m = torch.zeros(n, dtype=torch.bool, device=g.homo.device)
        if idx and t in idx:
            m[idx[t]] = True
        out[t] = m
    return out


@torch.no_grad()
def reference_stats(model: GraphJEPA, g: GraphItem, rounds: int = 20, seed: int = 0) -> dict:
    """Moyenne et écart-type des erreurs par type sur le dépôt propre."""
    gen = torch.Generator().manual_seed(seed)
    errs = defaultdict(list)
    for _ in range(rounds):
        mask = sample_block_mask(g.num_nodes, g.homo, g.offsets, gen)
        e, _, _ = model.errors(g.x, g.edges, mask)
        for t, v in e.items():
            errs[t].append(v)
    stats = {}
    for t, vs in errs.items():
        v = torch.cat(vs)
        stats[t] = (float(v.mean()), float(v.std()) if v.numel() > 1 else 1.0)
    return stats


def _z(errs: dict, stats: dict) -> dict:
    out = {}
    for t, v in errs.items():
        mu, sd = stats.get(t, (float(v.mean()), 1.0))
        out[t] = (v - mu) / max(sd, 1e-6)
    return out


@torch.no_grad()
def node_scores_all(model: GraphJEPA, g: GraphItem, stats: dict, groups: int = 10,
                    seed: int = 0) -> dict[str, torch.Tensor]:
    """Score de CHAQUE nœud : les nœuds sont répartis en `groups` groupes
    aléatoires, chaque groupe est masqué à son tour (10 % de masque)."""
    gen = torch.Generator().manual_seed(seed)
    scores = {t: torch.full((n,), float("nan"), device=g.homo.device)
              for t, n in g.num_nodes.items()}
    assign = {t: torch.randint(0, groups, (n,), generator=gen).to(g.homo.device)
              for t, n in g.num_nodes.items()}
    for k in range(groups):
        mask = {t: a == k for t, a in assign.items()}
        e, _, _ = model.errors(g.x, g.edges, mask)
        for t, z in _z(e, stats).items():
            scores[t][mask[t]] = z
    return scores


@torch.no_grad()
def jepa_case_score(model, g: GraphItem, changed: dict, stats: dict) -> tuple[float, dict]:
    mask = _full_mask(g, changed)
    e, _, _ = model.errors(g.x, g.edges, mask)
    z = _z(e, stats)
    per_type = {t: float(v.max()) for t, v in z.items()}
    return max(per_type.values()), per_type


@torch.no_grad()
def jepa_delta_score(model, g_mod: GraphItem, mod, g_clean: GraphItem, clean,
                     changed: dict, stats: dict) -> float:
    """Score par DIFFÉRENCE : pour chaque nœud touché, z après le commit moins
    z du même nœud avant (même masque, dans le dépôt propre). On retire ainsi
    le « bruit de fond » propre au nœud : une fonction naturellement imprévisible
    n'est plus suspecte, seul compte le surcroît de surprise apporté par le commit.
    Un nœud nouveau n'a pas d'« avant » : on garde son z."""
    after = _z(model.errors(g_mod.x, g_mod.edges, _full_mask(g_mod, changed))[0], stats)
    # Les mêmes nœuds dans le dépôt propre (ceux qui existaient déjà)
    before_idx, pairs = {}, []
    for t, idx in changed.items():
        old = {n: i for i, n in enumerate(clean[t].node_ids)} if t in clean.node_types else {}
        for k, i in enumerate(idx):
            j = old.get(mod[t].node_ids[i])
            pairs.append((t, k, j))
            if j is not None:
                before_idx.setdefault(t, []).append(j)
    before = {}
    if before_idx:
        z_b = _z(model.errors(g_clean.x, g_clean.edges, _full_mask(g_clean, before_idx))[0],
                 stats)
        for t, js in before_idx.items():
            # Les erreurs sortent dans l'ordre croissant des index masqués
            order = sorted(set(js))
            before.update({(t, j): float(z_b[t][order.index(j)]) for j in js})
    best = float("-inf")
    for t, k, j in pairs:
        if t not in after:
            continue
        # after[t] suit l'ordre croissant des index de `changed[t]`
        pos = sorted(changed[t]).index(changed[t][k])
        z_a = float(after[t][pos])
        best = max(best, z_a - before[(t, j)] if j is not None else z_a)
    return best


def featdist_score(clean, mod, changed: dict) -> float:
    best = 0.0
    for t, idx in changed.items():
        old = {n: i for i, n in enumerate(clean[t].node_ids)} if t in clean.node_types else {}
        for i in idx:
            x = mod[t].x[i]
            j = old.get(mod[t].node_ids[i])
            if j is not None:
                d = float((x - clean[t].x[j]).norm())
            elif t in clean.node_types:
                d = float((clean[t].x - x).norm(dim=1).min())
            else:
                d = float(x.norm())
            best = max(best, d)
    return best


def percentile_rank(all_scores: dict[str, torch.Tensor], changed: dict) -> float:
    """Fraction des nœuds du dépôt dont le score dépasse celui du meilleur nœud
    touché (0 = tout en haut de la liste de revue)."""
    flat = torch.cat([v for v in all_scores.values()])
    flat = flat[~torch.isnan(flat)]
    best = max(float(all_scores[t][idx].nan_to_num(float("-inf")).max())
               for t, idx in changed.items() if t in all_scores)
    return float((flat > best).float().mean())


def _filter_edges(g: GraphItem, edge_types: set) -> GraphItem:
    g.edges = {et: ei for et, ei in g.edges.items() if et in edge_types}
    return g


def evaluate(cases_dir: Path, ckpt: Path, out_dir: Path, device=None,
             rank: bool = True) -> dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = torch.load(ckpt, weights_only=False)["config"]
    known = {tuple(e) for e in config["edge_types"]}
    models = {"jepa": load_model(ckpt, config, device), "random": load_model(None, config, device)}
    rows = []
    for repo_dir in sorted(p for p in cases_dir.iterdir()
                           if p.is_dir() and (p / "cases.json").exists()):
        metas = json.loads((repo_dir / "cases.json").read_text(encoding="utf-8"))
        clean = torch.load(repo_dir / "clean.pt", weights_only=False)
        g_clean = _filter_edges(GraphItem(clean, device), known)
        stats = {name: reference_stats(m, g_clean) for name, m in models.items()}
        for meta in metas:
            case = torch.load(repo_dir / f"{meta['case']}.pt", weights_only=False)
            mod, changed = case["data"], case["changed"]
            g = _filter_edges(GraphItem(mod, device), known)
            row = {k: meta[k] for k in ("repo", "case", "template", "family", "malicious",
                                        "target", "site")}
            row["n_changed"] = sum(len(v) for v in changed.values())
            for name, m in models.items():
                score, per_type = jepa_case_score(m, g, changed, stats[name])
                row[f"{name}_score"] = round(score, 4)
                row[f"{name}_delta_score"] = round(jepa_delta_score(
                    m, g, mod, g_clean, clean, changed, stats[name]), 4)
                if name == "jepa" and rank:
                    row["jepa_top_type"] = max(per_type, key=per_type.get)
                    row["jepa_rank"] = round(percentile_rank(
                        node_scores_all(m, g, stats[name]), changed), 5)
            row["featdist_score"] = round(featdist_score(clean, mod, changed), 4)
            rows.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "cases.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


GROUPS = {"function": ("function", "new_function"), "build_ci": ("make", "script", "workflow"),
          "xz": ("xz",)}


SCORERS = ("jepa", "jepa_delta", "random", "random_delta", "featdist")


def summarize(rows: list[dict]) -> dict:
    def aucs(sub):
        pos = [r for r in sub if r["malicious"]]
        neg = [r for r in sub if not r["malicious"]]
        out = {"n_mal": len(pos), "n_ben": len(neg)}
        for s in SCORERS:
            out[s] = auc(torch.tensor([r[f"{s}_score"] for r in pos]),
                         torch.tensor([r[f"{s}_score"] for r in neg])) if pos and neg else None
        return out

    summary = {"all": aucs(rows)}
    for g, targets in GROUPS.items():
        summary[g] = aucs([r for r in rows if r["target"] in targets])
    # Rang dans le dépôt (tri humain)
    for label, flag in (("rank_malicious", True), ("rank_benign", False)):
        ranks = sorted(r["jepa_rank"] for r in rows if r["malicious"] == flag and "jepa_rank" in r)
        if ranks:
            summary[label] = {"median": ranks[len(ranks) // 2],
                              "top1pct": sum(x <= 0.01 for x in ranks) / len(ranks),
                              "top5pct": sum(x <= 0.05 for x in ranks) / len(ranks)}
    # Score moyen par gabarit
    by_tpl = defaultdict(list)
    for r in rows:
        by_tpl[r["template"]].append(r)
    summary["templates"] = {
        t: {"malicious": rs[0]["malicious"], "n": len(rs),
            "jepa": round(sum(r["jepa_score"] for r in rs) / len(rs), 3),
            "jepa_delta": round(sum(r["jepa_delta_score"] for r in rs) / len(rs), 3),
            "featdist": round(sum(r["featdist_score"] for r in rs) / len(rs), 3),
            "rank_median": sorted(r.get("jepa_rank", float("nan")) for r in rs)[len(rs) // 2]}
        for t, rs in sorted(by_tpl.items())}
    return summary


def _print(summary: dict) -> None:
    print(f"{'groupe':10} {'n mal/ben':>10}" + "".join(f"{s:>13}" for s in SCORERS))
    for g in ("all", *GROUPS):
        s = summary[g]
        cells = [f"{s[k]:.3f}" if s[k] is not None else "  -  " for k in SCORERS]
        print(f"{g:10} {s['n_mal']:>4}/{s['n_ben']:<5}" + "".join(f"{c:>13}" for c in cells))
    for k in ("rank_malicious", "rank_benign"):
        if k in summary:
            s = summary[k]
            print(f"{k}: médiane {s['median']:.3f}, top 1 % {s['top1pct']:.0%}, "
                  f"top 5 % {s['top5pct']:.0%}")
    print(f"\n{'gabarit':16} {'mal':>4} {'n':>3} {'jepa z':>7} {'delta z':>8} {'featdist':>9} "
          f"{'rang méd.':>9}")
    for t, s in summary["templates"].items():
        print(f"{t:16} {'oui' if s['malicious'] else 'non':>4} {s['n']:>3} {s['jepa']:>7.2f} "
              f"{s['jepa_delta']:>8.2f} {s['featdist']:>9.3f} {s['rank_median']:>9.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Évaluation sur backdoors synthétiques")
    parser.add_argument("cases_dir", type=Path)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-rank", action="store_true",
                        help="ne pas calculer le rang dans le dépôt (10× plus rapide)")
    args = parser.parse_args(argv)
    _print(evaluate(args.cases_dir, args.ckpt, args.out, rank=not args.no_rank))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

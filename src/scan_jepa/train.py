"""Entraînement du JEPA sur graphe (étape 6).

    python -m scan_jepa.train data/graphs --run runs/nuit1 --steps 60000 \\
        --val tqdm__tqdm sharkdp__hyperfine lz4__lz4 google__re2 bats-core__bats-core

Journal : runs/<nom>/log.csv (une ligne par point de mesure), poids :
runs/<nom>/last.pt et best.pt (meilleure AUC de validation).

Métrique de validation « corruption AUC » : sur des dépôts JAMAIS vus, on masque
des nœuds ; pour la moitié d'entre eux, on remplace le contenu réel par celui
d'un autre nœud du même type (une fonction « qui n'a rien à faire là »).
Si le modèle a appris ce qui est cohérent avec un contexte, l'erreur de
prédiction doit être plus élevée sur les nœuds corrompus : AUC > 0.5.
C'est une version miniature de la détection de backdoor.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import torch

from .features import NODE_TYPES, feature_dim
from .jepa import GraphJEPA, auc, sample_block_mask, variance_penalty


class GraphItem:
    """Un dépôt prêt pour l'entraînement (tenseurs + graphe homogène pour le masquage)."""

    def __init__(self, data, device: torch.device):
        self.name = getattr(data, "repo", "?")
        self.x = {t: data[t].x.to(device) for t in data.node_types if "x" in data[t]}
        self.edges = {et: data[et].edge_index.to(device) for et in data.edge_types}
        self.num_nodes = {t: x.shape[0] for t, x in self.x.items()}
        offsets, acc = {}, 0
        for t in self.x:
            offsets[t], acc = acc, acc + self.num_nodes[t]
        self.offsets = offsets
        homo = [torch.stack([ei[0] + offsets[s], ei[1] + offsets[d]])
                for (s, _, d), ei in self.edges.items() if s in offsets and d in offsets]
        self.homo = torch.cat(homo, 1) if homo else torch.zeros(2, 0, dtype=torch.long,
                                                                device=device)
        self.total = acc


def load_graphs(paths: list[Path], device: torch.device) -> list[GraphItem]:
    items = []
    for p in paths:
        # weights_only=False : fichiers produits par notre propre dataset.py
        data = torch.load(p, weights_only=False)
        items.append(GraphItem(data, device))
    return items


def masked_loss(model: GraphJEPA, g: GraphItem, gen: torch.Generator, var_weight: float):
    mask = sample_block_mask(g.num_nodes, g.homo, g.offsets, gen)
    errs, ctx, _ = model.errors(g.x, g.edges, mask)
    all_err = torch.cat(list(errs.values())) if errs else torch.zeros(1, device=g.homo.device)
    loss = all_err.mean()
    var = variance_penalty(ctx)
    return loss + var_weight * var, loss.detach(), var.detach(), ctx


@torch.no_grad()
def validate(model: GraphJEPA, graphs: list[GraphItem], seed: int = 1234) -> dict:
    """Perte de validation + AUC de détection de contenu corrompu."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    losses, pos, neg = [], [], []
    per_type: dict[str, list] = {}
    for g in graphs:
        mask = sample_block_mask(g.num_nodes, g.homo, g.offsets, gen)
        # Corruption : la moitié des nœuds masqués reçoit le contenu d'un autre nœud
        x_target, corrupt = {}, {}
        for t, x in g.x.items():
            m = mask[t]
            c = m & (torch.rand(m.shape[0], generator=gen).to(m.device) < 0.5)
            xt = x.clone()
            if c.any() and x.shape[0] > 1:
                donors = torch.randint(0, x.shape[0], (int(c.sum()),), generator=gen).to(x.device)
                xt[c] = x[donors]
            x_target[t], corrupt[t] = xt, c
        clean_errs, _, _ = model.errors(g.x, g.edges, mask)
        cor_errs, _, _ = model.errors(g.x, g.edges, mask, x_target_dict=x_target)
        for t in clean_errs:
            is_cor = corrupt[t][mask[t]]
            losses.append(clean_errs[t])
            pos.append(cor_errs[t][is_cor])
            neg.append(clean_errs[t][~is_cor])
            per_type.setdefault(t, [[], []])
            per_type[t][0].append(cor_errs[t][is_cor])
            per_type[t][1].append(clean_errs[t][~is_cor])
    model.train()
    out = {"val_loss": float(torch.cat(losses).mean()) if losses else float("nan"),
           "val_auc": auc(torch.cat(pos), torch.cat(neg)) if pos else float("nan")}
    for t, (p, n) in per_type.items():
        out[f"auc_{t}"] = auc(torch.cat(p), torch.cat(n))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entraînement JEPA sur graphe")
    parser.add_argument("graphs_dir", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--val", nargs="*", default=[], help="dépôts de validation")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--ema-start", type=float, default=0.996)
    parser.add_argument("--var-weight", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--max-hours", type=float, default=0, help="arrêt au bout de N heures")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb-project", default="",
                        help="journalise aussi sur Weights & Biases (clé : WANDB_API_KEY)")
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.run.mkdir(parents=True, exist_ok=True)

    files = sorted(args.graphs_dir.glob("*.pt"))
    val_files = [f for f in files if f.stem in set(args.val)]
    train_files = [f for f in files if f.stem not in set(args.val)]
    train = load_graphs(train_files, device)
    val = load_graphs(val_files, device)
    edge_types = sorted({et for g in train + val for et in g.edges})
    in_dims = {t: feature_dim(t) for t in NODE_TYPES}

    model = GraphJEPA(in_dims, edge_types, args.hidden, args.layers).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    config = vars(args) | {"device": str(device), "train": [g.name for g in train],
                           "val_repos": [g.name for g in val], "edge_types": edge_types,
                           "in_dims": in_dims}
    (args.run / "config.json").write_text(json.dumps(config, indent=1, default=str),
                                          encoding="utf-8")
    print(f"{len(train)} dépôts d'entraînement, {len(val)} de validation, "
          f"{sum(p.numel() for p in params) / 1e6:.2f} M paramètres, device={device}",
          flush=True)

    wandb_run = None
    if args.wandb_project:
        import wandb  # la clé est lue dans WANDB_API_KEY, jamais écrite sur disque
        try:
            wandb_run = wandb.init(project=args.wandb_project, name=args.run.name,
                                   config={k: v for k, v in config.items()
                                           if k not in ("edge_types",)},
                                   dir=str(args.run))
        except Exception as exc:  # réseau instable : on continue avec le CSV local
            print(f"wandb indisponible ({type(exc).__name__}) : journal local seulement",
                  flush=True)

    log_path = args.run / "log.csv"
    fields = ["step", "minutes", "lr", "ema", "loss", "var", "target_std", "val_loss",
              "val_auc"] + [f"auc_{t}" for t in NODE_TYPES]
    with open(log_path, "w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fields).writeheader()

    gen = torch.Generator().manual_seed(args.seed)
    start, best_auc = time.time(), -1.0
    run_loss = run_var = 0.0
    for step in range(1, args.steps + 1):
        # Taux d'apprentissage : échauffement linéaire puis décroissance cosinus
        if step <= args.warmup:
            lr = args.lr * step / args.warmup
        else:
            progress = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * progress))
        for group in opt.param_groups:
            group["lr"] = lr
        # Momentum EMA : de ema_start vers 1 (la cible se fige en fin d'entraînement)
        ema = 1 - (1 - args.ema_start) * 0.5 * (1 + math.cos(math.pi * step / args.steps))

        g = random.choice(train)
        total_loss, loss, var, _ = masked_loss(model, g, gen, args.var_weight)
        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        model.update_target(ema)
        run_loss += float(loss)
        run_var += float(var)
        if wandb_run is not None and step % args.log_every == 0:
            wandb_run.log({"train/loss": float(loss), "train/var_penalty": float(var),
                           "train/lr": lr, "train/ema": ema,
                           "train/graph_nodes": g.total}, step=step)

        if step % args.val_every == 0 or step == args.steps:
            with torch.no_grad():
                tgt = model.target(g.x, g.edges)
                # Écart-type moyen des embeddings cibles : ~0 = effondrement
                target_std = float(torch.cat([h for h in tgt.values()]).std(0).mean())
            row = {"step": step, "minutes": round((time.time() - start) / 60, 1),
                   "lr": f"{lr:.2e}", "ema": f"{ema:.5f}",
                   "loss": round(run_loss / args.val_every, 5),
                   "var": round(run_var / args.val_every, 5),
                   "target_std": round(target_std, 4)}
            run_loss = run_var = 0.0
            if val:
                row.update({k: round(v, 4) for k, v in validate(model, val).items()})
            with open(log_path, "a", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fields, extrasaction="ignore").writerow(row)
            print(json.dumps(row), flush=True)
            if wandb_run is not None:
                wandb_run.log({f"val/{k}" if k.startswith(("val_", "auc_")) else f"monitor/{k}": v
                               for k, v in row.items()
                               if k not in ("step", "lr", "ema", "loss", "var")
                               and isinstance(v, (int, float))}, step=step)
            ckpt = {"model": model.state_dict(), "config": config, "step": step}
            torch.save(ckpt, args.run / "last.pt")
            if val and row.get("val_auc", -1) > best_auc:
                best_auc = row["val_auc"]
                torch.save(ckpt, args.run / "best.pt")
        if args.max_hours and time.time() - start > args.max_hours * 3600:
            print(f"Arrêt : limite de {args.max_hours} h atteinte", flush=True)
            torch.save({"model": model.state_dict(), "config": config, "step": step},
                       args.run / "last.pt")
            break
    if wandb_run is not None:
        wandb_run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

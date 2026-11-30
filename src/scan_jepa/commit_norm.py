"""Piste B : normaliser l'écart du JEPA par la prévisibilité de l'endroit.

    python -m scan_jepa.commit_norm --ckpt runs/cjepa/best.pt --out runs/cjepa/err_head.pt

Certaines zones d'un dépôt sont imprévisibles (tests, données, changelogs) : le
JEPA s'y trompe toujours beaucoup, et une grosse erreur n'y signifie rien.
Analogie vision : l'incertitude aléatoire en segmentation (le bord d'un objet est
ambigu, une erreur y compte moins qu'au milieu).

Une petite tête, posée sur l'état du prédicteur GELÉ (qui ne voit que le
contexte, jamais le code ajouté), prédit la loi de log(distance) :
moyenne mu et écart-type sigma. Score d'une fenêtre : z = (log d - mu) / sigma,
« combien d'écarts-types au-dessus de l'erreur habituelle ICI ».
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from torch import nn

from .commit_jepa import CommitJEPA, CommitSet, distances, to_device

EPS = 1e-4


class ErrorHead(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 2))

    def forward(self, feat: torch.Tensor):
        mu, log_sigma = self.mlp(feat.float()).unbind(-1)
        return mu, log_sigma.clamp(-4, 2)


def gaussian_nll(x, mu, log_sigma):
    return ((x - mu) ** 2 / (2 * torch.exp(2 * log_sigma)) + log_sigma).mean()


def zscore(d: torch.Tensor, mu, log_sigma) -> torch.Tensor:
    return (torch.log(d.clamp_min(EPS)) - mu) / torch.exp(log_sigma)


def load_model(ckpt_path: Path, device):
    ckpt = torch.load(ckpt_path, weights_only=False)  # notre propre checkpoint
    cfg = ckpt["config"]
    model = CommitJEPA(cfg["hidden"], hypotheses=cfg["hypotheses"],
                       intent=cfg.get("intent", False)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def train_error_head(model, tset: CommitSet, max_nodes: int, device, steps: int = 3000,
                     batch: int = 8, windows: int = 16, lr: float = 1e-3, seed: int = 0):
    """Entraîne la tête (le JEPA reste gelé). Renvoie (tête, pertes)."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    head = ErrorHead(model.hidden).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        items = [tset.items[rng.randrange(len(tset))] for _ in range(batch)]
        b = to_device(tset.batch(items, max_nodes, windows, rng), device)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16,
                                             enabled=device.type == "cuda"):
            pred, feat = model(b, return_feat=True)
        d = distances(pred, b["target"]).min(1).values
        mu, ls = head(feat)
        loss = gaussian_nll(torch.log(d.clamp_min(EPS)), mu, ls)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return head, losses


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Tête d'erreur attendue (piste B)")
    p.add_argument("--ckpt", type=Path, default=Path("runs/cjepa/best.pt"))
    p.add_argument("--train", type=Path, default=Path("data/commit_ds/train"))
    p.add_argument("--out", type=Path, default=Path("runs/cjepa/err_head.pt"))
    p.add_argument("--steps", type=int, default=3000)
    args = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.ckpt, device)
    head, losses = train_error_head(model, CommitSet(args.train),
                                    2 ** ckpt["config"]["max_log2"], device, args.steps)
    for i in range(0, len(losses), 500):
        chunk = losses[i:i + 500]
        print(f"pas {i + len(chunk):>5} : NLL {sum(chunk) / len(chunk):.3f}", flush=True)
    torch.save({"head": head.state_dict(), "hidden": model.hidden}, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

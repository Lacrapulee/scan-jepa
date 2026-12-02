"""Tête semi-supervisée Deep SAD sur le JEPA gelé (étape 9).

Deep SAD (Ruff et al., 2020) : une projection z = φ(x) rassemble les exemples
normaux autour d'un centre c et repousse les anomalies étiquetées ; le score est
||z - c||². Ici x = features d'une FENÊTRE de diff :
    [ce que le contexte prédisait (feat JEPA), le vrai code (embedding cible),
     la surprise JEPA (distance)].

Étiquettes faibles : on sait qu'un COMMIT a introduit une vulnérabilité, pas quelles
lignes. Comme en segmentation faiblement supervisée (étiquette par image), on fait de
l'apprentissage multi-instances : pour un commit positif, seules ses k fenêtres les
plus suspectes sont repoussées (les autres peuvent être saines). Score d'un commit :
max sur ses fenêtres → une « carte » qui localise les lignes suspectes.

Rien n'est exécuté des dépôts analysés : on ne manipule que des embeddings.
"""

from __future__ import annotations

import random

import torch
import torch.nn as nn

from .commit_jepa import CommitSet, distances, to_device


@torch.no_grad()
def window_features(model, cset: CommitSet, max_nodes: int, device, items=None,
                    batch_size: int = 8, max_windows: int | None = None,
                    seed: int = 0) -> dict:
    """{item: Tensor [fenêtres, D]} avec D = hidden + 768 + 1 (JEPA gelé, sans
    message : la tête ne doit pas dépendre de ce qu'écrit l'attaquant)."""
    model.eval()
    rng = random.Random(seed)
    items = list(cset.items if items is None else items)
    out: dict = {}
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        b = to_device(cset.batch(chunk, max_nodes, max_windows=max_windows, rng=rng),
                      device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred, feat = model(b, return_feat=True, use_intent=False)
        d = distances(pred, b["target"]).min(1).values
        x = torch.cat([feat.float(), b["target"].float(), d.float()[:, None]], 1).cpu()
        for w, (item, _) in enumerate(b["ref"]):
            out.setdefault(item, []).append(x[w])
    return {k: torch.stack(v).half() for k, v in out.items()}


class SADHead(nn.Module):
    """φ sans biais (recommandation Deep SAD : évite la solution triviale z = c)."""

    def __init__(self, in_dim: int, hidden: int = 256, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden, bias=False), nn.GELU(),
                                 nn.Linear(hidden, out_dim, bias=False))
        self.register_buffer("center", torch.zeros(out_dim))
        # Standardisation figée par dimension (statistiques des fenêtres normales,
        # comme une BatchNorm en mode évaluation) : les trois blocs de features
        # n'ont pas la même échelle
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("sigma", torch.ones(in_dim))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x.float() - self.mu) / self.sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Score d'anomalie par fenêtre : ||φ(x) - c||²."""
        return ((self.embed(x) - self.center) ** 2).sum(-1)

    @torch.no_grad()
    def init_center(self, normal: torch.Tensor, eps: float = 0.1) -> None:
        normal = normal.float()
        self.mu.copy_(normal.mean(0))
        self.sigma.copy_(normal.std(0).clamp_min(1e-3))
        c = self.embed(normal).mean(0)
        # Coordonnées trop proches de 0 : faciles à atteindre pour tout le monde
        c[(c.abs() < eps) & (c < 0)] = -eps
        c[(c.abs() < eps) & (c >= 0)] = eps
        self.center.copy_(c)


def commit_score(head: SADHead, feats: torch.Tensor) -> float:
    with torch.no_grad():
        return float(head(feats).max())


def train_sad(normal: list[torch.Tensor], anomal: list[torch.Tensor], device,
              steps: int = 2000, batch: int = 32, eta: float = 1.0, mil_k: int = 2,
              lr: float = 1e-3, seed: int = 0, log_every: int = 0) -> SADHead:
    """normal / anomal : listes de commits, chacun un Tensor [fenêtres, D].

    Perte Deep SAD : fenêtres normales → ||z-c||² ; commits anormaux (MIL) → leurs
    k fenêtres au score le plus élevé reçoivent η / (||z-c||² + 1e-6)."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    head = SADHead(normal[0].shape[1]).to(device)
    head.init_center(torch.cat(normal[: min(len(normal), 500)]).to(device))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    for step in range(steps):
        nb = torch.cat([rng.choice(normal) for _ in range(batch)]).to(device)
        loss = head(nb).mean()
        if anomal:
            tops = []
            for f in (rng.choice(anomal) for _ in range(max(1, batch // 4))):
                s = head(f.to(device))
                tops.append(s.topk(min(mil_k, len(s))).values)
            loss = loss + eta * (1.0 / (torch.cat(tops) + 1e-6)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if log_every and step % log_every == 0:
            print(f"  pas {step} perte {float(loss.detach()):.4f}", flush=True)
    head.eval()
    return head


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    return sum((x > y) + 0.5 * (x == y) for x in pos for y in neg) / (len(pos) * len(neg))

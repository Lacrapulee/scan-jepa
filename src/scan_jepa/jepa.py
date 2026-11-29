"""JEPA sur graphe hétérogène (étape 6).

Parallèle avec I-JEPA (vision) :
  patch embedding        → projection linéaire des features de chaque type de nœud
  encodeur de contexte   → GNN hétérogène (GraphSAGE par type d'arête) sur le graphe
                           dont les nœuds masqués sont remplacés par un « mask token »
  encodeur cible (EMA)   → même GNN, poids = moyenne mobile de ceux du contexte,
                           appliqué au graphe COMPLET, sans gradient
  prédicteur             → MLP par type : embedding de contexte d'un nœud masqué
                           → embedding cible prédit
  blocs masqués          → graines tirées au hasard + une partie de leurs voisins

Détection (plus tard) : on masque les nœuds modifiés par un commit ; un écart
élevé entre prédit et réel = contenu inattendu vu son contexte.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import HeteroConv, SAGEConv


class HeteroEncoder(nn.Module):
    def __init__(self, in_dims: dict[str, int], edge_types: list[tuple[str, str, str]],
                 hidden: int = 256, layers: int = 3):
        super().__init__()
        self.inp = nn.ModuleDict({t: nn.Sequential(nn.Linear(d, hidden), nn.GELU(),
                                                   nn.Linear(hidden, hidden))
                                  for t, d in in_dims.items()})
        self.mask_token = nn.ParameterDict({t: nn.Parameter(torch.zeros(hidden))
                                            for t in in_dims})
        self.convs = nn.ModuleList([
            HeteroConv({et: SAGEConv(hidden, hidden) for et in edge_types}, aggr="sum")
            for _ in range(layers)])
        self.norms = nn.ModuleList([
            nn.ModuleDict({t: nn.LayerNorm(hidden) for t in in_dims}) for _ in range(layers)])

    def forward(self, x_dict: dict[str, torch.Tensor],
                edge_index_dict: dict[tuple, torch.Tensor],
                mask_dict: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        h = {t: self.inp[t](x) for t, x in x_dict.items()}
        if mask_dict:
            for t, m in mask_dict.items():
                if t in h and m.any():
                    h[t] = torch.where(m.unsqueeze(-1), self.mask_token[t].expand_as(h[t]), h[t])
        for conv, norm in zip(self.convs, self.norms):
            out = conv(h, edge_index_dict)
            # Connexion résiduelle : un type sans arête entrante garde sa valeur
            h = {t: norm[t](h[t] + F.gelu(out[t])) if t in out else norm[t](h[t])
                 for t in h}
        return h


class Predictor(nn.Module):
    def __init__(self, node_types: list[str], hidden: int = 256):
        super().__init__()
        self.mlp = nn.ModuleDict({t: nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(),
                                                   nn.Linear(2 * hidden, hidden))
                                  for t in node_types})

    def forward(self, t: str, h: torch.Tensor) -> torch.Tensor:
        return self.mlp[t](h)


class GraphJEPA(nn.Module):
    def __init__(self, in_dims: dict[str, int], edge_types: list[tuple[str, str, str]],
                 hidden: int = 256, layers: int = 3):
        super().__init__()
        self.context = HeteroEncoder(in_dims, edge_types, hidden, layers)
        self.target = copy.deepcopy(self.context)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.predictor = Predictor(list(in_dims), hidden)
        self.hidden = hidden

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        """Encodeur cible = moyenne mobile exponentielle de l'encodeur de contexte."""
        for pt, pc in zip(self.target.parameters(), self.context.parameters()):
            pt.mul_(momentum).add_(pc.detach(), alpha=1 - momentum)

    def errors(self, x_dict, edge_index_dict, mask_dict, x_target_dict=None):
        """Erreur de prédiction par nœud masqué, pour chaque type.

        x_target_dict : features vues par l'encodeur cible (par défaut les mêmes) ;
        on peut y injecter une corruption pour évaluer la détection."""
        ctx = self.context(x_dict, edge_index_dict, mask_dict)
        with torch.no_grad():
            tgt = self.target(x_target_dict or x_dict, edge_index_dict)
        errs, preds = {}, {}
        for t, m in mask_dict.items():
            if t not in ctx or not m.any():
                continue
            pred = self.predictor(t, ctx[t][m])
            # Cibles normalisées (comme I-JEPA) : l'échelle n'est pas un raccourci
            target = F.layer_norm(tgt[t][m], (self.hidden,))
            errs[t] = F.smooth_l1_loss(pred, target, reduction="none").mean(-1)
            preds[t] = pred
        return errs, ctx, preds


def variance_penalty(h_dict: dict[str, torch.Tensor]) -> torch.Tensor:
    """Garde-fou anti-effondrement (inspiré de VICReg) : pénalise les dimensions
    dont l'écart-type entre nœuds tombe sous 1. Faible poids : le JEPA (EMA +
    prédicteur) suffit normalement ; ceci protège un entraînement sans surveillance."""
    terms = [F.relu(1.0 - torch.sqrt(h.var(0) + 1e-4)).mean()
             for h in h_dict.values() if h.shape[0] > 1]
    return torch.stack(terms).mean() if terms else torch.tensor(0.0)


def sample_block_mask(num_nodes: dict[str, int], homo_edge_index: torch.Tensor,
                      offsets: dict[str, int], generator: torch.Generator,
                      seed_ratio: float = 0.03, expand_prob: float = 0.5,
                      max_ratio: float = 0.3) -> dict[str, torch.Tensor]:
    """Masque par blocs : graines au hasard, puis chaque voisin d'une graine est
    masqué avec probabilité `expand_prob` (sous-graphes contigus, comme les blocs
    de patchs d'I-JEPA)."""
    device = homo_edge_index.device
    total = sum(num_nodes.values())
    mask = torch.zeros(total, dtype=torch.bool, device=device)
    n_seeds = max(1, int(total * seed_ratio))
    seeds = torch.randperm(total, generator=generator)[:n_seeds].to(device)
    mask[seeds] = True
    if homo_edge_index.numel():
        src, dst = homo_edge_index
        keep = torch.rand(src.shape[0], generator=generator).to(device) < expand_prob
        mask[dst[mask[src] & keep]] = True
    if mask.float().mean() > max_ratio:  # plafond : il faut garder du contexte
        idx = mask.nonzero().squeeze(-1)
        drop = idx[torch.randperm(idx.numel(), generator=generator).to(device)
                   [: idx.numel() - int(total * max_ratio)]]
        mask[drop] = False
    return {t: mask[offsets[t]: offsets[t] + n] for t, n in num_nodes.items()}


def auc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """Aire sous la courbe ROC : probabilité qu'un positif ait un score plus élevé
    qu'un négatif (0.5 = hasard, 1.0 = séparation parfaite)."""
    if pos.numel() == 0 or neg.numel() == 0:
        return float("nan")
    scores = torch.cat([pos, neg]).float()
    ranks = scores.argsort().argsort().float() + 1
    r_pos = ranks[: pos.numel()].sum()
    return float((r_pos - pos.numel() * (pos.numel() + 1) / 2) / (pos.numel() * neg.numel()))

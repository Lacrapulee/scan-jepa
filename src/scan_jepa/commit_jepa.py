"""Étape 8b : JEPA de contexte multi-échelle sur les commits.

    python -m scan_jepa.commit_jepa data/commit_ds/train data/commit_ds/val --run runs/cjepa

Pour chaque commit sain, on prédit l'embedding UniXcoder (gelé) des fenêtres de
lignes AJOUTÉES, à partir du seul contexte : l'état du dépôt avant le commit.

  - Encodeur de contexte : projection par type de nœud, puis quelques couches de
    passage de messages (GNN) sur la boule des 2^K premiers nœuds du parcours en
    largeur depuis les ancres.
  - Pyramide : un jeton par échelle k ∈ PYRAMID, moyenne des 2^k premiers nœuds
    de la boule. Analogie image : une pyramide de caractéristiques (FPN), mais
    les « fenêtres » sont des boules de 1, 4, 16 … 4096 nœuds autour de la zone
    modifiée.
  - Prédicteur : petit transformer sur [requête, jetons de pyramide]. La requête
    = nœud d'ancrage de la fenêtre + échelle de la fenêtre (1, 2, 4, 8 lignes).
  - Sortie : M hypothèses (un commit ajoute du contenu varié au même endroit) ;
    perte « winner-takes-all » : seule l'hypothèse la plus proche est corrigée.

La cible est fixe (UniXcoder gelé), donc pas d'encodeur cible EMA ni de risque
d'effondrement : c'est une JEPA à « professeur » figé.

Le score d'une fenêtre (étape 8b-éval) = distance cosinus à l'hypothèse la plus
proche : élevée si le contenu ajouté est inattendu VU SON CONTEXTE.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.utils import scatter

from .commit_dataset import WINDOW_SCALES, kept_columns
from .features import ALL_RELATIONS, HASH_DIM, NODE_TYPES, NUMERIC, feature_dim

PYRAMID = (0, 2, 4, 6, 8, 10, 12)  # boules de 2^k nœuds
N_RELS = 2 * len(ALL_RELATIONS)    # chaque relation dans les deux sens
N_RANK = 13                        # rang BFS regroupé par log2 (0 … 12)
CODE_DIM = 768


def snap_dim(t: str) -> int:
    """Dimension des features d'un nœud de type t dans un instantané 8a."""
    removed = len(NUMERIC[t]) - len(kept_columns(t))
    return feature_dim(t) - removed - HASH_DIM + CODE_DIM


# --------------------------------------------------------------------------- données

class SnapStore:
    """Instantanés en mémoire (LRU), avec arêtes « à plat » en indices globaux."""

    def __init__(self, capacity: int = 1024):
        self.capacity = capacity
        self.cache: OrderedDict[Path, dict] = OrderedDict()

    def get(self, path: Path) -> dict:
        if path in self.cache:
            self.cache.move_to_end(path)
            return self.cache[path]
        raw = torch.load(path, weights_only=True)  # nos propres fichiers, sans pickle arbitraire
        off = raw["offsets"]
        src, dst, rel = [], [], []
        for (s, r, d), ei in raw["edges"].items():
            if ei.numel() == 0:
                continue
            # Les instantanés contiennent déjà les deux sens (`rev_<relation>`)
            rev = r.startswith("rev_")
            rid = 2 * ALL_RELATIONS.index(r[4:] if rev else r) + int(rev)
            a = ei[0] + off[s]
            src.append(a)
            dst.append(ei[1] + off[d])
            rel.append(torch.full_like(a, rid))
        empty = torch.zeros(0, dtype=torch.long)
        snap = {"types": raw["types"], "offsets": off, "total": raw["total"], "x": raw["x"],
                "src": torch.cat(src) if src else empty, "dst": torch.cat(dst) if dst else empty,
                "rel": torch.cat(rel) if rel else empty}
        self.cache[path] = snap
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return snap


def make_ball(snap: dict, bfs: torch.Tensor, max_nodes: int) -> dict:
    """Sous-graphe induit par les max_nodes premiers nœuds du parcours BFS.

    Les nœuds gardent l'ordre BFS : le nœud local i est le i-ème plus proche des
    ancres, ce qui rend la pyramide triviale (préfixes)."""
    ball = bfs[:max_nodes].long()
    pos = torch.full((snap["total"],), -1, dtype=torch.long)
    pos[ball] = torch.arange(len(ball))
    ps, pd = pos[snap["src"]], pos[snap["dst"]]
    keep = (ps >= 0) & (pd >= 0)
    types = snap["types"]
    bounds = torch.tensor([snap["offsets"][t] for t in types[1:]] + [snap["total"]])
    tid = torch.bucketize(ball, bounds, right=True)
    feats = {}
    for i, t in enumerate(types):
        sel = (tid == i).nonzero().squeeze(1)
        if len(sel):
            feats[t] = (sel, snap["x"][t][ball[sel] - snap["offsets"][t]])
    return {"size": len(ball), "pos": pos, "edges": torch.stack([ps[keep], pd[keep]]),
            "rel": snap["rel"][keep], "feats": feats}


class CommitSet:
    """Tous les exemples d'un dossier data/commit_ds/<split> (un sous-dossier par dépôt)."""

    def __init__(self, root: Path, store: SnapStore | None = None):
        self.store = store or SnapStore()
        self.repos = []
        for d in sorted(p for p in Path(root).iterdir() if (p / "samples.pt").exists()):
            data = torch.load(d / "samples.pt", weights_only=True)
            self.repos.append({"dir": d, "name": data["repo"], "samples": data["samples"],
                               "windows": data["windows"], "messages": data["messages"]})
        self.items = [(r, i) for r, repo in enumerate(self.repos)
                      for i in range(len(repo["samples"]))]

    def __len__(self) -> int:
        return len(self.items)

    def sample(self, item):
        r, i = item
        return self.repos[r], self.repos[r]["samples"][i]

    def message(self, item) -> torch.Tensor | None:
        """Embedding du message d'un exemple, ou None s'il n'est pas informatif."""
        repo, smp = self.sample(item)
        if not smp.get("informative"):
            return None
        return repo["messages"][smp["msg_index"]].float()

    def batch(self, items, max_nodes: int, max_windows: int | None = None,
              rng: random.Random | None = None, messages: list | None = None) -> dict:
        """Assemble plusieurs exemples en un seul graphe (boules disjointes).

        messages : remplace le message de chaque exemple (embedding ou None),
        pour tester un message mensonger ou échangé ; par défaut le sien."""
        feats: dict[str, list] = {}
        edges, rels, ranks, node_sample = [], [], [], []
        ball_start, ball_size = [], []
        w_target, w_scale, w_anchor, w_sample, w_ref = [], [], [], [], []
        msgs, has_msg = [], []
        n = 0
        for s, item in enumerate(items):
            repo, smp = self.sample(item)
            m = self.message(item) if messages is None else messages[s]
            has_msg.append(m is not None)
            msgs.append(m if m is not None else torch.zeros(CODE_DIM))
            snap = self.store.get(repo["dir"] / f"snap_{smp['snapshot']}.pt")
            ball = make_ball(snap, smp["bfs"], max_nodes)
            for t, (sel, x) in ball["feats"].items():
                feats.setdefault(t, []).append((sel + n, x))
            edges.append(ball["edges"] + n)
            rels.append(ball["rel"])
            local = torch.arange(ball["size"])
            ranks.append(torch.log2(local.float() + 1).floor().long().clamp(max=N_RANK - 1))
            node_sample.append(torch.full((ball["size"],), s))
            ball_start.append(n)
            ball_size.append(ball["size"])
            a, b = smp["win_slice"]
            idx = list(range(b - a))
            if max_windows is not None and len(idx) > max_windows:
                idx = (rng or random).sample(idx, max_windows)
            idx = torch.tensor(idx, dtype=torch.long)
            w_target.append(repo["windows"][a:b][idx].float())
            w_scale.append(smp["win_scale"][idx].long())
            w_anchor.append(ball["pos"][smp["win_anchor"][idx].long()] + n)
            w_sample.append(torch.full((len(idx),), s))
            w_ref += [(item, int(j)) for j in idx]
            n += ball["size"]
        return {
            "feats": {t: (torch.cat([a for a, _ in v]), torch.cat([x for _, x in v]))
                      for t, v in feats.items()},
            "num_nodes": n, "edges": torch.cat(edges, 1), "rel": torch.cat(rels),
            "rank": torch.cat(ranks), "node_sample": torch.cat(node_sample),
            "ball_start": torch.tensor(ball_start), "ball_size": torch.tensor(ball_size),
            "target": F.normalize(torch.cat(w_target), dim=-1),
            "scale": torch.cat(w_scale), "anchor": torch.cat(w_anchor),
            "win_sample": torch.cat(w_sample), "ref": w_ref,
            "msg": torch.stack(msgs), "has_msg": torch.tensor(has_msg),
        }


def to_device(batch: dict, device) -> dict:
    out = {}
    for k, v in batch.items():
        if k == "feats":
            out[k] = {t: (i.to(device), x.to(device)) for t, (i, x) in v.items()}
        elif torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


# --------------------------------------------------------------------------- modèle

class RelLayer(nn.Module):
    """Passage de messages : moyenne des voisins, message marqué par sa relation."""

    def __init__(self, hidden: int):
        super().__init__()
        self.rel = nn.Embedding(N_RELS, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(nn.Linear(2 * hidden, 2 * hidden), nn.GELU(),
                                 nn.Linear(2 * hidden, hidden))

    def forward(self, h, edges, rel):
        x = self.norm(h)
        msg = x[edges[0]] + self.rel(rel)
        agg = scatter(msg, edges[1], dim=0, dim_size=h.shape[0], reduce="mean")
        return h + self.mlp(torch.cat([x, agg], 1))


class CommitJEPA(nn.Module):
    def __init__(self, hidden: int = 256, gnn_layers: int = 3, pred_layers: int = 2,
                 hypotheses: int = 4, heads: int = 4, intent: bool = False):
        super().__init__()
        self.hidden, self.hypotheses, self.intent = hidden, hypotheses, intent
        if intent:
            # Étape 8c : l'intention déclarée (message du commit) devient un jeton du
            # prédicteur ; un jeton appris « pas d'intention » la remplace quand le
            # message est absent, non informatif ou masqué à l'entraînement.
            self.msg_proj = nn.Sequential(nn.LayerNorm(CODE_DIM), nn.Linear(CODE_DIM, hidden))
            self.no_intent = nn.Parameter(torch.zeros(hidden))
        self.proj = nn.ModuleDict({t: nn.Sequential(nn.LayerNorm(snap_dim(t)),
                                                    nn.Linear(snap_dim(t), hidden))
                                   for t in NODE_TYPES})
        self.rank = nn.Embedding(N_RANK, hidden)
        self.gnn = nn.ModuleList(RelLayer(hidden) for _ in range(gnn_layers))
        self.level = nn.Embedding(len(PYRAMID), hidden)
        self.query = nn.Parameter(torch.zeros(hidden))
        self.win_scale = nn.Embedding(len(WINDOW_SCALES), hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, 4 * hidden, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.predictor = nn.TransformerEncoder(layer, pred_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, hypotheses * CODE_DIM)

    def encode(self, batch: dict) -> torch.Tensor:
        n = batch["num_nodes"]
        h = torch.zeros(n, self.hidden, device=batch["rank"].device)
        for t, (idx, x) in batch["feats"].items():
            h = h.index_copy(0, idx, self.proj[t](x.float()).to(h.dtype))
        h = h + self.rank(batch["rank"])
        for layer in self.gnn:
            h = layer(h, batch["edges"], batch["rel"])
        return h

    def pyramid(self, h: torch.Tensor, batch: dict) -> torch.Tensor:
        """[S, len(PYRAMID), H] : moyenne des 2^k premiers nœuds de chaque boule."""
        cs = torch.cat([h.new_zeros(1, h.shape[1]), h.float().cumsum(0)])
        start, size = batch["ball_start"], batch["ball_size"]
        lens = torch.stack([torch.clamp(size, max=2 ** k) for k in PYRAMID], 1)  # [S, L]
        pooled = (cs[start[:, None] + lens] - cs[start][:, None]) / lens[..., None]
        return pooled + self.level.weight[None]

    def forward(self, batch: dict, max_level: torch.Tensor | None = None,
                return_feat: bool = False, use_intent=True):
        """Hypothèses normalisées [W, M, 768]. max_level[w] : dernier niveau de
        pyramide visible par la fenêtre w (None = tous). return_feat : renvoie
        aussi l'état du prédicteur [W, H] (pour la tête d'erreur attendue).
        use_intent : booléen, ou masque [S] des exemples dont on montre le message."""
        h = self.encode(batch)
        pyr = self.pyramid(h, batch)[batch["win_sample"]]          # [W, L, H]
        q = h[batch["anchor"]] + self.query + self.win_scale(batch["scale"])
        tokens = [q[:, None]]
        if self.intent:
            show = batch["has_msg"]
            if isinstance(use_intent, torch.Tensor):
                show = show & use_intent
            elif not use_intent:
                show = torch.zeros_like(show)
            it = torch.where(show[:, None], self.msg_proj(batch["msg"].float()),
                             self.no_intent[None].expand(len(show), -1))
            tokens.append(it[batch["win_sample"]][:, None].to(q.dtype))
        seq = torch.cat(tokens + [pyr.to(q.dtype)], 1)
        mask = None
        if max_level is not None:
            lv = torch.arange(len(PYRAMID), device=q.device)[None]
            mask = torch.cat([torch.zeros(len(q), len(tokens), dtype=torch.bool,
                                          device=q.device), lv > max_level[:, None]], 1)
        out = self.predictor(seq, src_key_padding_mask=mask)[:, 0]
        feat = self.out_norm(out)
        pred = F.normalize(self.head(feat).view(-1, self.hypotheses, CODE_DIM).float(), dim=-1)
        return (pred, feat) if return_feat else pred


def distances(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Distance cosinus [W, M] entre chaque hypothèse et la cible."""
    return 1 - (pred * target[:, None]).sum(-1)


def wta_loss(d: torch.Tensor, relax: float = 0.05) -> torch.Tensor:
    """Winner-takes-all relâché : la meilleure hypothèse apprend, les autres un peu
    (sinon certaines ne seraient jamais choisies et resteraient « mortes »)."""
    return d.min(1).values.mean() + relax * d.mean()


def kmeans_baseline(targets: torch.Tensor, scales: torch.Tensor, m: int,
                    iters: int = 25, seed: int = 0) -> torch.Tensor:
    """Référence SANS contexte : M centres (k-means sphérique) par échelle de fenêtre.
    Le modèle doit faire mieux, sinon il n'exploite pas le contexte."""
    g = torch.Generator().manual_seed(seed)
    centers = torch.zeros(len(WINDOW_SCALES), m, targets.shape[1])
    for j in range(len(WINDOW_SCALES)):
        x = targets[scales == j]
        if len(x) == 0:
            continue
        c = x[torch.randint(len(x), (m,), generator=g)].clone()
        for _ in range(iters):
            assign = (x @ c.T).argmax(1)
            for k in range(m):
                if (assign == k).any():
                    c[k] = F.normalize(x[assign == k].mean(0), dim=0)
        centers[j] = c
    return centers


# --------------------------------------------------------------------------- entraînement

@torch.no_grad()
def validate(model, vset: CommitSet, items, centers, max_nodes, device, batch_size=8):
    """Distance moyenne (meilleure hypothèse) : modèle complet, modèle restreint au
    niveau 0 de la pyramide (contexte local), et référence sans contexte."""
    model.eval()
    acc = defaultdict(list)
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        b = to_device(vset.batch(chunk, max_nodes), device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            full = model(b)
            local = model(b, torch.zeros_like(b["scale"]))
            if model.intent:
                # Sans message, et avec le message d'un AUTRE commit (échange) :
                # si l'intention sert, le bon message doit faire mieux que les deux.
                none = model(b, use_intent=False)
                msgs = [vset.message(it) for it in chunk]
                swapped = to_device(vset.batch(chunk, max_nodes,
                                               messages=msgs[1:] + msgs[:1]), device)
                swap = model(swapped)
        d = distances(full, b["target"]).min(1).values
        acc["full"].append(d.cpu())
        acc["local"].append(distances(local, b["target"]).min(1).values.cpu())
        c = centers.to(device)[b["scale"]]
        acc["baseline"].append(distances(c, b["target"]).min(1).values.cpu())
        acc["scale"].append(b["scale"].cpu())
        if model.intent:
            has = b["has_msg"][b["win_sample"]]
            acc["nointent"].append(distances(none, b["target"]).min(1).values.cpu())
            acc["swap"].append(distances(swap, b["target"]).min(1).values.cpu())
            acc["has"].append(has.cpu())
    model.train()
    res = {k: torch.cat(v) for k, v in acc.items()}
    out = {f"val_{k}": float(res[k].mean()) for k in ("full", "local", "baseline")}
    if model.intent and res["has"].any():
        h = res["has"]
        out["val_nointent"] = float(res["nointent"].mean())
        out["msg_gain"] = float((res["nointent"][h] - res["full"][h]).mean())
        out["swap_gain"] = float((res["swap"][h] - res["full"][h]).mean())
    for j, lines in enumerate(WINDOW_SCALES):
        sel = res["scale"] == j
        if sel.any():
            out[f"gain_{lines}l"] = float(res["baseline"][sel].mean() - res["full"][sel].mean())
    return out


def train_targets(tset: CommitSet, limit: int = 50_000, seed: int = 0):
    """Sous-échantillon des fenêtres d'entraînement pour la référence k-means."""
    ts, ss = [], []
    for repo in tset.repos:
        for smp in repo["samples"]:
            a, b = smp["win_slice"]
            ts.append(repo["windows"][a:b].float())
            ss.append(smp["win_scale"].long())
    t, s = F.normalize(torch.cat(ts), dim=-1), torch.cat(ss)
    if len(t) > limit:
        idx = torch.randperm(len(t), generator=torch.Generator().manual_seed(seed))[:limit]
        t, s = t[idx], s[idx]
    return t, s


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="JEPA de contexte multi-échelle (étape 8b)")
    p.add_argument("train_dir", type=Path)
    p.add_argument("val_dir", type=Path)
    p.add_argument("--run", type=Path, default=Path("runs/cjepa"))
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--batch", type=int, default=8, help="commits par pas")
    p.add_argument("--windows", type=int, default=16, help="fenêtres par commit et par pas")
    p.add_argument("--max-log2", type=int, default=12, help="boule de 2^K nœuds au plus")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--hypotheses", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--level-drop", type=float, default=0.5,
                   help="part des fenêtres dont la pyramide est tronquée au hasard")
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--val-samples", type=int, default=600)
    p.add_argument("--patience", type=int, default=8, help="validations sans progrès")
    p.add_argument("--intent", action="store_true",
                   help="étape 8c : conditionne la prédiction sur le message du commit")
    p.add_argument("--intent-drop", type=float, default=0.5,
                   help="part des commits dont le message est masqué à l'entraînement")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wandb-project", default="")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_nodes = 2 ** args.max_log2
    args.run.mkdir(parents=True, exist_ok=True)

    tset, vset = CommitSet(args.train_dir), CommitSet(args.val_dir)
    print(f"train : {len(tset)} commits / {len(tset.repos)} dépôts ; "
          f"val : {len(vset)} commits / {len(vset.repos)} dépôts", flush=True)
    t, s = train_targets(tset)
    centers = kmeans_baseline(t, s, args.hypotheses)
    # Validation : sous-ensemble fixe, trié par instantané (chaque fichier chargé une fois)
    vitems = random.Random(1).sample(vset.items, min(args.val_samples, len(vset)))
    vitems.sort(key=lambda it: (it[0], vset.sample(it)[1]["snapshot"]))

    model = CommitJEPA(args.hidden, hypotheses=args.hypotheses, intent=args.intent).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    warmup = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: min(1, (st + 1) / warmup)
        * 0.5 * (1 + math.cos(math.pi * min(st, args.steps) / args.steps)))
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["params"] = sum(q.numel() for q in model.parameters())
    print(f"modèle : {config['params'] / 1e6:.1f} M paramètres, {device}", flush=True)

    wandb_run = None
    if args.wandb_project:
        import wandb  # clé lue dans WANDB_API_KEY, jamais écrite sur disque
        try:
            wandb_run = wandb.init(project=args.wandb_project, name=args.run.name,
                                   config=config, dir=str(args.run))
        except Exception as exc:
            print(f"wandb indisponible ({type(exc).__name__}) : journal local seulement")

    log = open(args.run / "log.jsonl", "w", encoding="utf-8")
    best, bad, t0, running = float("inf"), 0, time.time(), []
    for step in range(1, args.steps + 1):
        items = [tset.items[rng.randrange(len(tset))] for _ in range(args.batch)]
        b = to_device(tset.batch(items, max_nodes, args.windows, rng), device)
        # Troncature aléatoire de la pyramide : le modèle apprend à prédire à
        # chaque échelle de contexte (utile pour le canal « surprise par échelle »)
        lvl = torch.full_like(b["scale"], len(PYRAMID) - 1)
        drop = torch.rand(len(lvl), device=device) < args.level_drop
        lvl[drop] = torch.randint(0, len(PYRAMID), (int(drop.sum()),), device=device)
        # Masquage de l'intention : le modèle doit savoir prédire avec ET sans
        # message (le canal « écart d'intention » compare les deux)
        show = torch.rand(len(items), device=device) >= args.intent_drop
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model(b, lvl, use_intent=show)
        d = distances(pred, b["target"])
        loss = wta_loss(d)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(float(loss.detach()))
        if wandb_run is not None and step % 50 == 0:
            wandb_run.log({"train/loss": sum(running[-50:]) / len(running[-50:]),
                           "train/lr": sched.get_last_lr()[0],
                           "train/nodes": b["num_nodes"],
                           "train/used_hyp": int(d.argmin(1).unique().numel())}, step=step)
        if step % args.val_every == 0 or step == args.steps:
            row = {"step": step, "minutes": round((time.time() - t0) / 60, 1),
                   "train_loss": sum(running) / len(running)}
            running = []
            row.update(validate(model, vset, vitems, centers, max_nodes, device))
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if wandb_run is not None:
                wandb_run.log({f"val/{k}": v for k, v in row.items()
                               if k not in ("step", "minutes", "train_loss")}, step=step)
            ckpt = {"model": model.state_dict(), "config": config, "step": step,
                    "centers": centers}
            torch.save(ckpt, args.run / "last.pt")
            if row["val_full"] < best - 1e-4:
                best, bad = row["val_full"], 0
                torch.save(ckpt, args.run / "best.pt")
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"arrêt anticipé au pas {step}", flush=True)
                    break
    log.close()
    if wandb_run is not None:
        wandb_run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

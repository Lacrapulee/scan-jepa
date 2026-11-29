"""Étape 8a : commits rejoués → exemples pour le JEPA multi-échelle conditionné.

    python -m scan_jepa.commit_dataset data/history_train data/commit_ds/train

Pour chaque commit sain, un exemple contient :
  - le CONTEXTE : l'état du dépôt avant le commit (instantané de graphe), dont
    les nœuds portent leurs features numériques (SANS compteurs-signatures) et
    l'embedding UniXcoder de leur contenu ;
  - les ANCRES : les nœuds de l'instantané où le commit intervient (le nœud
    modifié, ou son fichier si le nœud est nouveau) ;
  - la PYRAMIDE de contexte : l'ordre de parcours en largeur depuis les ancres ;
    la boule d'échelle k = les 2^k premiers nœuds de cet ordre. Les nœuds très
    connectés (« hubs », ex. dep::py::os) sont inclus mais pas développés,
    sinon toute boule engloberait le dépôt dès 2 sauts ;
  - les CIBLES : les fenêtres ajoutées par le commit (1, 2, 4 et 8 lignes),
    embeddées par UniXcoder gelé, avec l'ancre de leur nœud ;
  - l'INTENTION : l'embedding du message, et un indicateur « message informatif ».
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import deque
from pathlib import Path

import torch

from .features import NODE_TYPES, NUMERIC
from .history import load_text_store
from .patchcore import touched_windows
from .triage_eval import node_is_doc

WINDOW_SCALES = (1, 2, 4, 8)
MAX_WINDOWS = 64
MAX_BALL = 4096
HUB_DEGREE = 200
SIGNATURE_FEATURES = {"n_eval", "n_pipe_to_shell", "n_dynamic_commands", "untrusted_input_in_run"}
TEXT_TYPES = ("Function", "BuildStep", "File")
_JUNK = re.compile(r"^(wip|fix|fixes|update|updates|typo|cleanup|minor|misc|tmp|test|\.)\W*$",
                   re.I)


def informative(message: str) -> bool:
    """Un message « wip » ou « fix » n'apporte pas d'intention exploitable."""
    first = message.strip().split("\n")[0]
    return len(first.split()) >= 3 and not _JUNK.match(first)


def kept_columns(t: str) -> list[int]:
    """Colonnes des features de base conservées (on retire les compteurs-signatures)."""
    return [i for i, (name, _) in enumerate(NUMERIC[t]) if name not in SIGNATURE_FEATURES]


class Snapshot:
    """Instantané de graphe préparé : features, index global, adjacence non orientée."""

    def __init__(self, data, texts: dict[str, str], embedder):
        self.types = [t for t in NODE_TYPES if t in data.node_types]
        self.offsets, acc = {}, 0
        for t in self.types:
            self.offsets[t], acc = acc, acc + len(data[t].node_ids)
        self.total = acc
        self.global_id = {n: self.offsets[t] + i for t in self.types
                          for i, n in enumerate(data[t].node_ids)}
        self.file_ids = {n: self.global_id[n] for n in data["File"].node_ids} \
            if "File" in self.types else {}
        self.x = {}
        for t in self.types:
            n_num = len(NUMERIC[t])
            base = data[t].x[:, :n_num][:, kept_columns(t)]
            # Le reste des colonnes (one-hot, degrés) est conservé tel quel ;
            # le sac de tokens haché (256 dernières colonnes) est remplacé par UniXcoder
            rest = data[t].x[:, n_num:-256]
            code = torch.zeros(len(data[t].node_ids), 768)
            if t in TEXT_TYPES:
                ids = data[t].node_ids
                code = embedder.embed([texts.get(n, "") for n in ids])
            else:
                code = torch.cat([data[t].x[:, -256:], torch.zeros(code.shape[0], 512)], 1)
            self.x[t] = torch.cat([base, rest, code], 1).to(torch.float16)
        self.edges = {et: data[et].edge_index for et in data.edge_types}
        neigh: list[set[int]] = [set() for _ in range(self.total)]
        for (s, _, d), ei in self.edges.items():
            for a, b in ei.t().tolist():
                ga, gb = self.offsets[s] + a, self.offsets[d] + b
                neigh[ga].add(gb)
                neigh[gb].add(ga)
        self.neigh = [sorted(n) for n in neigh]

    def bfs_order(self, anchors: list[int], limit: int = MAX_BALL) -> list[int]:
        seen, order, queue = set(anchors), list(anchors), deque(anchors)
        while queue and len(order) < limit:
            u = queue.popleft()
            if len(self.neigh[u]) > HUB_DEGREE and u not in anchors:
                continue  # hub : inclus, pas développé
            for v in self.neigh[u]:
                if v not in seen:
                    seen.add(v)
                    order.append(v)
                    queue.append(v)
                    if len(order) >= limit:
                        break
        return order

    def save(self, path: Path) -> None:
        torch.save({"types": self.types, "offsets": self.offsets, "total": self.total,
                    "x": self.x, "edges": self.edges}, path)


MAX_DIR_ANCHORS = 4


def anchor_of(node_id: str, snap: Snapshot) -> list[int]:
    """Ancres d'un nœud touché : lui-même s'il existait, sinon son fichier, sinon
    (fichier nouveau) les fichiers existants du même dossier, puis des dossiers
    parents. Comme pour un objet inséré dans une zone vide d'une image : son
    contexte est le voisinage spatial."""
    if node_id in snap.global_id:
        return [snap.global_id[node_id]]
    path = node_id.split("::")[0]
    if path in snap.global_id:
        return [snap.global_id[path]]
    parts = path.split("/")[:-1]
    while True:
        prefix = "/".join(parts)
        found = sorted(gid for n, gid in snap.file_ids.items()
                       if "/".join(n.split("/")[:-1]) == prefix)
        if found or not parts:
            return found[:MAX_DIR_ANCHORS]
        parts = parts[:-1]


def commit_windows(texts: dict, snap: Snapshot, rng: random.Random,
                   max_windows: int = MAX_WINDOWS):
    """Ancres et fenêtres ajoutées d'un commit {nœud: (avant, après)}.

    Renvoie (ancres triées, [(texte, indice d'échelle, ancre du nœud)]) ; les
    nœuds de documentation sont ignorés."""
    anchors = {}
    for node in texts:
        a = anchor_of(node, snap)
        if a and not node_is_doc(node):
            anchors[node] = a
    all_anchors = sorted({a for v in anchors.values() for a in v})
    wins = []
    for node, (before, after) in texts.items():
        if node not in anchors:
            continue
        for j, k in enumerate(WINDOW_SCALES):
            wins += [(w, j, anchors[node][0]) for w in touched_windows(before, after or "", k)]
    if len(wins) > max_windows:
        wins = rng.sample(wins, max_windows)
    return all_anchors, wins


def sample_fields(snap: Snapshot, anchors: list[int], wins: list, start: int) -> dict:
    """Champs communs d'un exemple : ancres, ordre BFS, fenêtres."""
    return {
        "anchors": anchors,
        "bfs": torch.tensor(snap.bfs_order(anchors), dtype=torch.int32),
        "win_slice": (start, start + len(wins)),
        "win_scale": torch.tensor([j for _, j, _ in wins], dtype=torch.int8),
        "win_anchor": torch.tensor([a for _, _, a in wins], dtype=torch.int32),
    }


def build_repo(repo_dir: Path, out_dir: Path, embedder, seed: int = 0) -> dict:
    store = load_text_store(repo_dir)
    records = [json.loads(line) for line in
               (repo_dir / "commits.jsonl").read_text(encoding="utf-8").splitlines()]
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    snaps: dict[str, Snapshot] = {}
    samples, skipped = [], {"pas de texte": 0, "pas d'ancre": 0, "pas de fenêtre": 0}
    win_emb, msg_emb = [], []
    for rec in records:
        if not rec.get("texts") or not rec.get("snapshot"):
            skipped["pas de texte"] += 1
            continue
        sid = rec["snapshot"]
        if sid not in snaps:
            data = torch.load(repo_dir / "snapshots" / f"{sid}.pt", weights_only=False)
            # Textes de l'instantané : ceux de l'état parent du commit qui l'a créé
            owner = next(r for r in records if r.get("parent") == sid and r.get("parent_texts"))
            texts = {n: store[h] for n, h in owner["parent_texts"].items()}
            embedder.max_tokens = 512
            snaps[sid] = Snapshot(data, texts, embedder)
            snaps[sid].save(out_dir / f"snap_{sid}.pt")
        snap = snaps[sid]
        all_anchors, wins = commit_windows(rec["texts"], snap, rng)
        if not all_anchors:
            skipped["pas d'ancre"] += 1
            continue
        if not wins:
            skipped["pas de fenêtre"] += 1
            continue
        embedder.max_tokens = 256  # mêmes réglages que patchcore : cache partagé
        e = embedder.embed([w for w, _, _ in wins])
        start = sum(x.shape[0] for x in win_emb)
        win_emb.append(e.to(torch.float16))
        msg_emb.append(embedder.embed([rec["message"][:2000] or " "]).to(torch.float16))
        samples.append({
            "sha": rec["sha"], "date": rec["date"], "snapshot": sid,
            "message": rec["message"].split("\n")[0][:200],
            "informative": informative(rec["message"]),
            **sample_fields(snap, all_anchors, wins, start),
            "msg_index": len(msg_emb) - 1,
        })
    if samples:
        torch.save({"samples": samples, "windows": torch.cat(win_emb),
                    "messages": torch.cat(msg_emb), "repo": repo_dir.name},
                   out_dir / "samples.pt")
    return {"repo": repo_dir.name, "samples": len(samples), "snapshots": len(snaps),
            "skipped": skipped}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exemples pour le JEPA de commits")
    parser.add_argument("history_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--repos", nargs="*", default=None)
    args = parser.parse_args(argv)
    from .code_embed import CodeEmbedder
    embedder = CodeEmbedder(cache_dir=Path("data/embed_cache/unixcoder-base"), batch_size=64)
    repos = sorted(p for p in args.history_dir.iterdir() if (p / "commits.jsonl").exists())
    for repo_dir in repos:
        if args.repos and repo_dir.name not in args.repos:
            continue
        if (args.out_dir / repo_dir.name / "samples.pt").exists():
            continue  # reprise
        stats = build_repo(repo_dir, args.out_dir / repo_dir.name, embedder)
        embedder.cache.flush()
        print(json.dumps(stats, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

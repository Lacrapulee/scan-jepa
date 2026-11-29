"""Construction du jeu de données : un HeteroData par dépôt, sauvegardé en .pt.

    python -m scan_jepa.dataset repos/train data/graphs --workers 6

Chaque dépôt est analysé STATIQUEMENT (rien n'est exécuté), converti en graphe,
puis en HeteroData. Un dépôt déjà traité n'est pas recalculé (relancer la
commande reprend là où elle s'était arrêtée).
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def build_one(repo: Path, out_dir: Path, graph_only: bool = False) -> dict:
    """Analyse un dépôt et sauvegarde son HeteroData. Renvoie des statistiques.

    Le graphe networkx est mis en cache (out_dir/nx/*.pkl) : l'analyse statique,
    la partie la plus longue, ne dépend pas de PyTorch et n'est faite qu'une fois.
    graph_only : s'arrêter après le cache (utile tant que PyTorch n'est pas là)."""
    logging.disable(logging.WARNING)  # les avertissements de parsing inondent la sortie
    from .graph import graph_from_repo

    out = out_dir / f"{repo.name}.pt"
    if out.exists():
        return {"repo": repo.name, "status": "déjà fait"}
    start = time.time()
    cache = out_dir / "nx" / f"{repo.name}.pkl"
    if cache.exists():
        graph = pickle.loads(cache.read_bytes())
    else:
        graph = graph_from_repo(repo)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(graph))
    if graph_only:
        return {"repo": repo.name, "status": "graphe en cache",
                "seconds": round(time.time() - start, 1),
                "nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()}
    import torch

    from .features import graph_to_heterodata
    data = graph_to_heterodata(graph, repo)
    data.repo = repo.name
    torch.save(data, out)
    return {
        "repo": repo.name, "status": "ok", "seconds": round(time.time() - start, 1),
        "nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Construit les graphes d'entraînement")
    parser.add_argument("repos_dir", type=Path, help="dossier contenant un dépôt par sous-dossier")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--graph-only", action="store_true",
                        help="ne construire que les graphes networkx (sans PyTorch)")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    repos = sorted(p for p in args.repos_dir.iterdir() if p.is_dir())
    stats = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_one, r, args.out_dir, args.graph_only): r
                   for r in repos}
        for fut in as_completed(futures):
            repo = futures[fut]
            try:
                s = fut.result()
            except Exception as exc:  # un dépôt qui échoue ne bloque pas les autres
                s = {"repo": repo.name, "status": f"ERREUR {type(exc).__name__}: {exc}"}
            stats.append(s)
            print(json.dumps(s, ensure_ascii=False), flush=True)
    (args.out_dir / "build_stats.json").write_text(
        json.dumps(sorted(stats, key=lambda s: s["repo"]), indent=1, ensure_ascii=False),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

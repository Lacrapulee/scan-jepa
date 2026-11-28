"""CLI : python -m scan_jepa <dépôt> [--png out.png] [--graphml out.graphml]"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .extract_python import extract_repo
from .graph import build_graph, write_graphml


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scan_jepa", description="Graphe fonctions + appels d'un dépôt Python")
    parser.add_argument("repo", type=Path, help="racine du dépôt à analyser")
    parser.add_argument("--png", type=Path, help="chemin du rendu PNG")
    parser.add_argument("--graphml", type=Path, help="chemin de l'export GraphML")
    parser.add_argument("--edges", action="store_true", help="affiche toutes les arêtes")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    if not args.repo.is_dir():
        parser.error(f"dossier introuvable : {args.repo}")

    result = extract_repo(args.repo)
    graph = build_graph(result)
    s = graph.graph
    print(f"Fichiers analysés : {s['n_files']} (ignorés : {s['n_skipped_files']})")
    print(f"Fonctions (nœuds) : {graph.number_of_nodes()}")
    print(f"Arêtes calls      : {graph.number_of_edges()}")
    print(f"Appels non résolus: {s['n_unresolved_call_sites']} / {s['n_call_sites']}")

    if args.edges:
        for u, v, d in graph.edges(data=True):
            print(f"  {u}  ->  {v}" + (f"  (x{d['weight']})" if d["weight"] > 1 else ""))
    if args.graphml:
        write_graphml(graph, args.graphml)
        print(f"GraphML écrit : {args.graphml}")
    if args.png:
        from .visualize import draw_graph  # import tardif : matplotlib est lent
        draw_graph(graph, args.png, title=args.repo.resolve().name)
        print(f"PNG écrit     : {args.png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

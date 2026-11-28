"""CLI : python -m scan_jepa <dépôt> [--png out.png] [--graphml out.graphml] ..."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .graph import count_by_kind, graph_from_repo, subgraph_of_kinds, write_graphml

ALL_KINDS = ["Function", "File", "Asset", "Dependency", "BuildStep", "CIJob"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scan_jepa",
        description="Graphe hétérogène d'un dépôt (Python, Rust, C/C++)")
    parser.add_argument("repo", type=Path, help="racine du dépôt à analyser")
    parser.add_argument("--png", type=Path, help="chemin du rendu PNG")
    parser.add_argument("--graphml", type=Path, help="chemin de l'export GraphML")
    parser.add_argument("--kinds", default=",".join(ALL_KINDS),
                        help="types de nœuds à dessiner dans le PNG, séparés par des "
                             "virgules (défaut : tous)")
    parser.add_argument("--edges", default="",
                        help="affiche les arêtes de ces types (ex. imports,references ; "
                             "'all' pour toutes)")
    parser.add_argument("--top-entropy", type=int, default=0, metavar="N",
                        help="affiche les N fichiers d'entropie la plus élevée")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    if not args.repo.is_dir():
        parser.error(f"dossier introuvable : {args.repo}")

    graph = graph_from_repo(args.repo)
    s = graph.graph
    nodes, edges = count_by_kind(graph)
    print("Nœuds  : " + ", ".join(f"{k}={nodes.get(k, 0)}" for k in ALL_KINDS))
    print("Arêtes : " + ", ".join(f"{k}={v}" for k, v in sorted(edges.items())))
    print(f"{'langage':<8} {'fichiers':>8} {'erreurs':>8} {'appels':>8} "
          f"{'non rés.':>9} {'imports non rés.':>17}")
    for lang in ("python", "rust", "c_cpp", "build"):
        if s.get(f"{lang}_files"):
            print(f"{lang:<8} {s[f'{lang}_files']:>8} {s[f'{lang}_parse_errors']:>8} "
                  f"{s[f'{lang}_call_sites']:>8} {s[f'{lang}_unresolved_calls']:>9} "
                  f"{s[f'{lang}_unresolved_imports']:>17}")
    resolutions = {}
    for _, _, k, d in graph.edges(keys=True, data=True):
        if k == "calls":
            resolutions[d["resolution"]] = resolutions.get(d["resolution"], 0) + 1
    print("Arêtes calls par résolution : "
          + ", ".join(f"{r}={n}" for r, n in sorted(resolutions.items())))

    if args.edges:
        wanted = None if args.edges == "all" else set(args.edges.split(","))
        for u, v, k, d in sorted(graph.edges(keys=True, data=True)):
            if wanted is None or k in wanted:
                extra = f" [{d['match']}]" if "match" in d else ""
                extra += " [embeds]" if d.get("embeds") else ""
                extra += f" [{d['resolution']}]" if "resolution" in d else ""
                extra += f" [@{d['ref']}{' épinglé' if d.get('pinned') else ''}]" \
                    if d.get("ref") else ""
                weight = f" (x{d['weight']})" if d.get("weight", 1) > 1 else ""
                print(f"  {k:<10} {u}  ->  {v}{extra}{weight}")

    # Signaux de risque relevés dans le shell et la CI
    risky = [(n, d) for n, d in graph.nodes(data=True)
             if d.get("n_eval") or d.get("n_pipe_to_shell")
             or d.get("untrusted_input_in_run") or d.get("trigger_pull_request_target")]
    if risky:
        print("\nSignaux à relire :")
        for n, d in sorted(risky)[:30]:
            flags = [f"{k}={d[k]}" for k in ("n_eval", "n_pipe_to_shell") if d.get(k)]
            flags += [k for k in ("untrusted_input_in_run", "trigger_pull_request_target")
                      if d.get(k)]
            print(f"  {n}  ({', '.join(flags)})")

    if args.top_entropy:
        files = sorted(((d["entropy"], n, d) for n, d in graph.nodes(data=True)
                        if d["kind"] in ("File", "Asset")), reverse=True)
        print(f"\nTop {args.top_entropy} entropie (bits/octet) :")
        for entropy, n, d in files[: args.top_entropy]:
            magic = f" magic={d['magic']}" if d["magic"] else ""
            print(f"  {entropy:5.2f}  {d['kind']:<5}  {d['size']:>9} o  {n}{magic}")

    if args.graphml:
        write_graphml(graph, args.graphml)
        print(f"GraphML écrit : {args.graphml}")
    if args.png:
        from .visualize import draw_graph  # import tardif : matplotlib est lent
        kinds = set(args.kinds.split(","))
        draw_graph(subgraph_of_kinds(graph, kinds), args.png,
                   title=args.repo.resolve().name)
        print(f"PNG écrit     : {args.png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

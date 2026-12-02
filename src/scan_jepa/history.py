"""Étape 5 : historique Git → un état du dépôt par commit, nœuds touchés et textes.

    python -m scan_jepa.history repos/train data/history --repos tqdm_tqdm lz4_lz4 -n 150

Analogie vision : jusqu'ici on retouchait nous-mêmes les images (injections) ;
ici on prend la VRAIE séquence d'images d'une vidéo, chaque commit étant le
passage d'une image à la suivante. C'est ce qui donnera le vrai taux de fausses
alertes : un commit sain ajoute souvent du contenu réellement nouveau.

SÉCURITÉ : lecture seule de l'historique.
  - aucun checkout ni worktree : les fichiers sont lus par `git cat-file --batch`
    et écrits par NOTRE code dans une copie de travail ;
  - hooks désactivés (core.hooksPath → dossier vide), pas de pilote de diff
    externe ni de textconv, pas de fsmonitor, config système ignorée ;
  - liens symboliques et sous-modules ignorés (jamais suivis).

Pour chaque commit (chaîne --first-parent, les N plus récents, consécutifs pour
réutiliser l'extraction : l'état « après » du commit i est l'état « avant » du
commit i+1), on enregistre dans commits.jsonl : SHA, parent, date, message,
fichiers modifiés, nœuds touchés et leurs textes avant/après. L'e-mail des
auteurs n'est PAS enregistré (inutile, et donnée personnelle).
"""

from __future__ import annotations

import argparse
import hashlib
import fnmatch
import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

MAX_BLOB = 8 * 1024 * 1024
MAX_FILES_PER_COMMIT = 200
_EMPTY_HOOKS = Path(tempfile.gettempdir()) / "scan_jepa_empty_hooks"


def _git_cmd(repo: Path, *args: str) -> list[str]:
    _EMPTY_HOOKS.mkdir(exist_ok=True)
    return ["git", "-c", f"core.hooksPath={_EMPTY_HOOKS}", "-c", "core.fsmonitor=false",
            "-c", "diff.external=", "-c", "core.pager=cat", "-C", str(repo), *args]


def _git_env() -> dict:
    env = dict(os.environ)
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0", "GIT_PAGER": "cat",
                "GIT_EXTERNAL_DIFF": "", "GIT_OPTIONAL_LOCKS": "0"})
    return env


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(_git_cmd(repo, *args), capture_output=True, check=True,
                          env=_git_env()).stdout


class CatFile:
    """Lecture d'objets Git par `git cat-file --batch` (un seul processus)."""

    def __init__(self, repo: Path):
        self.proc = subprocess.Popen(_git_cmd(repo, "cat-file", "--batch"),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     env=_git_env())

    def read(self, sha: str) -> bytes | None:
        self.proc.stdin.write(sha.encode() + b"\n")
        self.proc.stdin.flush()
        header = self.proc.stdout.readline().split()
        if len(header) < 3 or header[1] == b"missing":
            return None
        size = int(header[2])
        data = self.proc.stdout.read(size)
        self.proc.stdout.read(1)  # saut de ligne final
        return data

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()


@dataclass
class Commit:
    sha: str
    parents: list[str]
    date: int
    message: str


def list_commits(repo: Path, n: int, mode: str = "first-parent",
                 until: str = "HEAD") -> list[Commit]:
    """Les n commits les plus récents jusqu'à `until` (révision ; HEAD par défaut),
    du plus ancien au plus récent.

    mode "first-parent" : la chaîne principale (merges compris, comparés à leur
      premier parent) ; commits consécutifs.
    mode "no-merges" : tous les commits ordinaires, y compris ceux des branches
      fusionnées (un merge est ainsi DÉCOMPOSÉ en ses commits) ; chacun est
      comparé à son propre parent.
    Un commit dont le parent est hors de l'historique récupéré (clone
    superficiel) est écarté."""
    sel = ["--first-parent"] if mode == "first-parent" else ["--no-merges", "--topo-order"]
    raw = git(repo, "log", *sel, f"-n{n + 1}", "--format=%H%x00%P%x00%at%x00%B%x1e",
              until, "--").decode("utf-8", "replace")
    commits = []
    for rec in raw.split("\x1e"):
        rec = rec.strip("\n")
        if not rec:
            continue
        sha, parents, date, msg = rec.split("\x00", 3)
        commits.append(Commit(sha, parents.split(), int(date), msg.strip()))
    # Frontière du clone superficiel : ces commits ont un parent absent
    shallow_file = Path(repo) / git(repo, "rev-parse", "--git-path", "shallow").decode().strip()
    boundary = set(shallow_file.read_text().split()) if shallow_file.exists() else set()
    commits = [c for c in commits if c.parents and c.sha not in boundary]
    return list(reversed(commits[:n]))


def tree_entries(repo: Path, rev: str) -> dict[str, str]:
    """Chemin → SHA de blob pour les fichiers ordinaires (ni liens ni sous-modules)."""
    out = {}
    raw = git(repo, "ls-tree", "-r", "-z", "--full-tree", rev)
    for entry in raw.split(b"\x00"):
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        mode, typ, sha = meta.split()
        if typ == b"blob" and mode in (b"100644", b"100755"):
            out[path.decode("utf-8", "surrogateescape")] = sha.decode()
    return out


class TreeMirror:
    """Copie de travail qui reflète un arbre Git ; on la fait passer d'un commit à
    l'autre en n'écrivant que les fichiers qui changent."""

    def __init__(self, repo: Path, dest: Path, exclude: tuple[str, ...] = ()):
        self.repo, self.root = repo, dest
        # Motifs (fnmatch) de chemins ignorés, ex. « *.phpt » : les 16 000 fichiers de
        # test de php-src rendraient chaque graphe 5 fois plus gros
        self.exclude = tuple(exclude)
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        self.cat = CatFile(repo)
        self.entries: dict[str, str] = {}

    def _safe_path(self, rel: str) -> Path | None:
        p = (self.root / rel).resolve()
        root = self.root.resolve()
        return p if root in p.parents else None  # refuse « ../ » et chemins absolus

    def sync(self, rev: str) -> list[tuple[str, str]]:
        """Met la copie dans l'état de `rev`. Renvoie [(statut, chemin)]."""
        new = tree_entries(self.repo, rev)
        if self.exclude:
            new = {r: s for r, s in new.items()
                   if not any(fnmatch.fnmatch(r, pat) for pat in self.exclude)}
        changes = []
        for rel in self.entries.keys() - new.keys():
            p = self._safe_path(rel)
            if p and p.exists():
                p.unlink()
            changes.append(("D", rel))
        for rel, sha in new.items():
            old = self.entries.get(rel)
            if old == sha:
                continue
            p = self._safe_path(rel)
            if p is None:
                continue
            data = self.cat.read(sha)
            if data is None or len(data) > MAX_BLOB:
                continue
            # Un chemin peut passer de fichier à dossier (ou l'inverse) d'un commit
            # à l'autre : on libère la place avant d'écrire
            if p.is_dir():
                shutil.rmtree(p)
            for anc in reversed(p.relative_to(self.root.resolve()).parents):
                a = self.root.resolve() / anc
                if a != self.root.resolve() and a.is_file():
                    a.unlink()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            changes.append(("A" if old is None else "M", rel))
        self.entries = new
        return sorted(changes, key=lambda c: c[1])

    def close(self) -> None:
        self.cat.close()
        shutil.rmtree(self.root, ignore_errors=True)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:32]


def load_text_store(repo_dir: Path) -> dict[str, str]:
    store = {}
    path = repo_dir / "texts_store.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            h, t = json.loads(line)
            store[h] = t
    return store


def commits_from_shas(repo: Path, shas: list[str]) -> list[Commit]:
    """Commits donnés explicitement (ex. commits étiquetés), du plus ancien au plus
    récent ; les commits racines (sans parent) sont écartés."""
    if not shas:
        return []
    raw = git(repo, "log", "--no-walk=unsorted", "--format=%H%x00%P%x00%at%x00%B%x1e",
              *shas, "--").decode("utf-8", "replace")
    commits = []
    for rec in raw.split("\x1e"):
        rec = rec.strip("\n")
        if not rec:
            continue
        sha, parents, date, msg = rec.split("\x00", 3)
        if parents.split():
            commits.append(Commit(sha, parents.split(), int(date), msg.strip()))
    return sorted(commits, key=lambda c: c.date)


def build_history(repo: Path, out_dir: Path, n: int = 150, mode: str = "first-parent",
                  snapshot_every: int = 0, until: str = "HEAD",
                  shas: list[str] | None = None,
                  exclude: tuple[str, ...] = ()) -> list[dict]:
    """Rejoue les n derniers commits et enregistre les nœuds touchés.

    Pour chaque commit, `parent_texts` (nœud → hash) décrit l'état AVANT le
    commit : c'est la banque mémoire « locale » de ce commit. Les textes sont
    stockés une seule fois dans texts_store.jsonl (hash → texte).

    snapshot_every > 0 : tous les N commits, le HeteroData de l'état parent est
    sauvegardé (snapshots/<sha>.pt) ; chaque commit référence l'instantané le
    plus récent (`snapshot`), qui donne la structure du graphe de contexte.
    N = 1 : structure exacte pour chaque commit (validation)."""
    import torch

    from .features import graph_to_heterodata
    from .graph import graph_from_repo
    from .inject import changed_nodes, node_texts

    logging.disable(logging.WARNING)
    commits = commits_from_shas(repo, shas) if shas else list_commits(repo, n, mode, until)
    dest = out_dir / repo.name
    dest.mkdir(parents=True, exist_ok=True)
    if not commits:
        return []
    mirror = TreeMirror(repo, out_dir / "_work" / repo.name, exclude)
    records = []
    store: dict[str, str] = {}

    def index(texts: dict[str, str]) -> dict[str, str]:
        out = {}
        for node, t in texts.items():
            h = text_hash(t)
            store.setdefault(h, t)
            out[node] = h
        return out

    state = None  # SHA dont la copie de travail reflète l'état
    snapshot = None
    snap_dir = dest / "snapshots"
    try:
        for i, c in enumerate(commits):
            if state != c.parents[0]:
                # Commit non consécutif (branche) : on recharge l'état de SON parent
                mirror.sync(c.parents[0])
                graph = graph_from_repo(mirror.root)
                data = graph_to_heterodata(graph, mirror.root)
                texts = node_texts(graph, mirror.root)
            parent_index = index(texts)
            if snapshot_every and i % snapshot_every == 0:
                snap_dir.mkdir(exist_ok=True)
                torch.save(data, snap_dir / f"{c.parents[0]}.pt")
                snapshot = c.parents[0]
            files = mirror.sync(c.sha)
            rec = {"sha": c.sha, "parent": c.parents[0], "date": c.date, "message": c.message,
                   "is_merge": len(c.parents) > 1, "files": files,
                   "parent_texts": parent_index, "snapshot": snapshot}
            if len(files) > MAX_FILES_PER_COMMIT:
                rec["skipped"] = "trop de fichiers"
            new_graph = graph_from_repo(mirror.root)
            new_data = graph_to_heterodata(new_graph, mirror.root)
            if "skipped" not in rec:
                changed = changed_nodes(data, new_data)
                ids = [new_data[t].node_ids[i] for t, v in changed.items() for i in v]
                after = node_texts(new_graph, mirror.root, ids)
                rec["changed"] = {t: [new_data[t].node_ids[i] for i in v]
                                  for t, v in changed.items()}
                rec["texts"] = {k: [texts.get(k), v] for k, v in after.items()}
                rec["removed"] = sorted(k for k in texts if k not in new_graph)
            records.append(rec)
            # L'état après ce commit devient l'état avant le suivant
            graph, data = new_graph, new_data
            texts = node_texts(graph, mirror.root)
            state = c.sha
    finally:
        mirror.close()
    with open(dest / "commits.jsonl", "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(dest / "texts_store.jsonl", "w", encoding="utf-8") as fh:
        for h, t in store.items():
            fh.write(json.dumps([h, t], ensure_ascii=False) + "\n")
    (dest / "meta.json").write_text(json.dumps({"mode": mode, "n": n}), encoding="utf-8")
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Historique Git → commits rejoués")
    parser.add_argument("repos_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--repos", nargs="+", required=True)
    parser.add_argument("-n", type=int, default=150, help="commits récents par dépôt")
    parser.add_argument("--mode", choices=["first-parent", "no-merges"], default="first-parent")
    parser.add_argument("--snapshot-every", type=int, default=0)
    parser.add_argument("--shas-file", type=Path, default=None,
                        help="JSON {dépôt: [sha, ...]} : rejoue ces commits précis")
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="motifs de chemins ignorés (ex. '*.phpt')")
    parser.add_argument("--until", default="HEAD",
                        help="révision de fin (ex. état d'un dépôt avant un incident)")
    args = parser.parse_args(argv)
    for name in args.repos:
        recs = build_history(args.repos_dir / name, args.out_dir, args.n, args.mode,
                             args.snapshot_every, args.until,
                             json.loads(args.shas_file.read_text(encoding="utf-8")).get(name)
                             if args.shas_file else None, tuple(args.exclude))
        n_changed = sum(1 for r in recs if r.get("texts"))
        print(json.dumps({"repo": name, "commits": len(recs), "with_changes": n_changed}),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

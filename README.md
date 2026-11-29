# Scan-JEPA

Détection de modifications malveillantes dans un dépôt Git (backdoors, attaques
en plusieurs étapes comme xz-utils) **sans signature**, par prédiction latente
(JEPA) sur un graphe du dépôt. L'outil sert au **tri pour la revue humaine** :
il signale les commits surprenants, il ne bloque rien.

> Projet de recherche en cours : les résultats et l'architecture évoluent.

## Principe

1. **Extraction statique** d'un dépôt en graphe hétérogène : fonctions (Python,
   Rust, C/C++, shell), fichiers, étapes de build (Makefile, GitHub Actions,
   build.rs), assets binaires (taille, entropie), dépendances ; arêtes
   `calls`, `contains`, `imports`, `references`, `executes`, `reads`/`writes`,
   `depends_on`.
2. **Historique Git** rejoué commit par commit (nœuds touchés, textes avant/après,
   message).
3. **Scores** appris uniquement sur des dépôts sains :
   - nouveauté multi-échelle par fenêtres glissantes de lignes (type PatchCore,
     embeddings UniXcoder gelés) ;
   - JEPA sur graphe : prédiction du contenu ajouté à partir du contexte
     (boules de 2^k nœuds) et, à terme, de l'intention déclarée (message).
4. **Évaluation** par injection de backdoors synthétiques et taux de fausses
   alertes sur de vrais commits sains.

## Sécurité

Les dépôts analysés peuvent être malveillants : **rien n'est jamais exécuté**.
L'analyse est purement statique (`ast`, tree-sitter) ; l'historique est lu par
`git cat-file` (aucun checkout, hooks, filtres et textconv désactivés). Les
dépôts analysés se placent dans `repos/`, jamais dans `tests/`. Les poids du
modèle de code sont chargés en safetensors, sans `trust_remote_code`.

## Installation

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows ; source .venv/bin/activate ailleurs
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,ml]"
pytest
```

## Modules principaux (`src/scan_jepa/`)

| Module | Rôle |
|---|---|
| `graph.py`, `extract_*.py`, `shell.py` | dépôt → graphe (analyse statique) |
| `features.py`, `dataset.py` | graphe → `HeteroData` (PyTorch Geometric) |
| `jepa.py`, `train.py` | JEPA sur graphe (masquage de nœuds) |
| `inject.py`, `evaluate.py` | backdoors synthétiques et évaluation |
| `code_embed.py`, `patchcore.py` | embeddings UniXcoder, nouveauté par fenêtres |
| `history.py`, `triage_eval.py` | historique Git, fausses alertes sur commits réels |
| `commit_dataset.py` | exemples pour le JEPA multi-échelle conditionné |

## Licence

[PolyForm Noncommercial 1.0.0](LICENSE.md) : libre pour la recherche,
l'enseignement, l'étude personnelle et toute organisation non commerciale
(universités, organismes publics de recherche, associations). **Toute
utilisation commerciale est interdite** sans accord séparé avec l'auteur.

Copyright (c) 2026 Gauthier N.

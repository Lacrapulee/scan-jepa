# Scan-JEPA

Détection de modifications malveillantes dans un dépôt Git (backdoors, attaques
en plusieurs étapes comme xz-utils) **sans signature**, par prédiction latente
(JEPA) sur un graphe du dépôt. L'outil sert au **tri pour la revue humaine** :
il classe les commits du plus suspect au moins suspect, il ne bloque rien.

> Projet de recherche en cours. Les résultats ci-dessous sont **préliminaires**
> (peu de vraies attaques disponibles, banc synthétique écrit par nous) : voir
> [Limites](#limites).

## Principe

L'idée vient de la vision par ordinateur (I-JEPA, détection d'anomalies
industrielles) : on masque une zone, on prédit son **embedding** à partir du
contexte, et un grand écart entre prédiction et réalité signale une anomalie.

Pour un commit :

1. **Contexte** : le dépôt juste avant le commit, extrait statiquement en graphe
   hétérogène : fonctions (Python, Rust, C/C++, shell), fichiers, étapes de build
   (Makefile, CMake, GitHub Actions, build.rs), assets binaires (taille, entropie),
   dépendances ; arêtes `calls`, `contains`, `imports`, `references`,
   `executes`, `reads`/`writes`, `depends_on`.
2. **Masque** : les zones modifiées par le commit sont cachées.
3. **Prédiction** : un GNN encode le voisinage (boules de 2^k nœuds autour de la
   modification) ; un prédicteur transformer prédit l'embedding UniXcoder (gelé)
   du code ajouté, avec plusieurs hypothèses (winner-takes-all).
4. **Intention** : la même prédiction est faite avec et sans le message du
   commit. Si le message rend le code *plus* surprenant (« Fix typo » qui ajoute
   un `eval`), c'est suspect.
5. **Score** : distance prédiction ↔ réalité, calibrée par taille de commit et
   fusionnée (Fisher) avec une baseline de nouveauté par plus proche voisin
   (PatchCore sur fenêtres de lignes).

Le modèle est entraîné **uniquement sur des dépôts sains**. Une tête
semi-supervisée optionnelle (Deep SAD) peut ensuite apprendre à partir de
commits ayant introduit des vulnérabilités connues (CVE).

## Résultats

Budget de revue : un humain lit les x % de commits les plus suspects. Tout
commit sain lu est une fausse alerte.

### Backdoors synthétiques (194 injections, 11 gabarits, 5 dépôts de validation)

Part des backdoors détectées selon la part des 317 commits sains récents lus
(attaquant « réaliste » : il réutilise le message d'un vrai commit du même
fichier).

| Score | 1 % | 5 % | **10 %** | 20 % |
| --- | --- | --- | --- | --- |
| Semgrep (865 règles publiques) | 5 % | 35 % | **35 %** | 35 % |
| Expressions régulières de « pouvoirs » (exec, réseau, eval…) | 7 % | 46 % | **61 %** | 79 % |
| JEPA (ensemble de 3 graines, `fis_robust`) | 26 % | 66 % | **83 %** | 91 % |
| **Fusion Semgrep + JEPA** | 45 % | 78 % | **97 %** | 99,5 % |

Recouvrement à 10 % : 120 backdoors vues par les deux, **41 par le JEPA seul**
(scripts piégés, imitations de xz, décodage + exécution, `dlopen`), 31 par les
outils seuls (surtout des workflows GitHub Actions), 2 par aucun.

Autres résultats sur ce banc (intervalles de confiance par bootstrap apparié) :

- le message de commit aide : l'ensemble JEPA + intention réduit les fausses
  alertes à 90 % de rappel de 27 % (PatchCore) à 16 % (écart IC95 [−21 %, −2 %]) ;
- contre un attaquant **adaptatif** (qui choisit, avec accès au modèle, le
  message le moins suspect parmi 8), le gain n'est plus significatif.

### Vraies attaques

Rang du commit malveillant parmi les commits récents du dépôt (1 = le plus
suspect).

| Commit | Semgrep | JEPA |
| --- | --- | --- |
| php-src 2021, backdoor « zerodium » (`c730aa26`) | aucune alerte | **4 / 39** |
| php-src 2021, ré-application (`2b0f239b`) | aucune alerte | 11 / 39 |
| xz-utils 2024, ajout des fichiers de test piégés (`cf44e4b7`) | aucune alerte | 38 / 200 |
| xz-utils 2024, sabotage Landlock, un « . » dans CMake (`328c52da`) | aucune alerte | 143 / 200 |
| xz-utils 2024, mise à jour des binaires piégés (`6e636819`) | non noté | non noté |

Semgrep n'émet aucune alerte sur les 200 commits récents de xz. Le JEPA fait
remonter la backdoor php dans les 10 % les plus suspects, mais **rate
l'essentiel de l'attaque xz** : un sabotage d'un caractère et une charge
binaire ne sont pas « surprenants » au sens sémantique.

### Vulnérabilités réelles (commits ayant introduit une CVE)

curl (149 CVE) + nDPI, mruby, OpenSC, libxml2 (193 bugs OSS-Fuzz), découpage
temporel, test = 102 commits fautifs récents vs 85 témoins de la même époque.

| Score | AUC (5 dépôts) | AUC (curl) |
| --- | --- | --- |
| Taille du commit seule | 0,57 | 0,59 |
| Semgrep | 0,53 | 0,56 |
| JEPA | 0,60 | 0,68 |
| Fusion JEPA + Deep SAD (étiquettes CVE) | 0,66 | 0,77 |

La tête supervisée apprend « à quoi ressemble un bug de sécurité en C » ; seule,
elle devient aveugle aux backdoors synthétiques (AUC 0,40). Fusionnée avec le
JEPA, elle garde l'essentiel des deux.

## Limites

- **Banc synthétique circulaire** : les gabarits d'injection et le détecteur
  sont écrits par la même personne ; les chiffres synthétiques sont optimistes.
- **Très peu de vraies attaques** (2 attaques, 5 commits) : aucune conclusion
  statistique sur les vraies backdoors.
- **Angles morts** : contenu des binaires, changements d'un caractère,
  différences entre tarball de release et Git (cœur de l'attaque xz).
- **Baselines** : pas encore de comparaison à un LLM relecteur ni à CodeQL
  (qui exige de compiler, donc d'exécuter le build, ce que l'on s'interdit).
- Les expressions régulières de « pouvoirs » ont été écrites en connaissant les
  vraies attaques : leurs rangs sur xz/php ne sont pas rapportés comme résultat.

## Sécurité

Les dépôts analysés peuvent être malveillants : **rien n'est jamais exécuté**.
L'analyse est purement statique (`ast`, tree-sitter, Semgrep en mode analyse) ;
l'historique est lu par `git cat-file` (aucun checkout, hooks, filtres et
textconv désactivés). Les dépôts analysés se placent dans `repos/`, jamais dans
`tests/`. Les poids du modèle de code sont chargés en safetensors, sans
`trust_remote_code`.

## Installation

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows ; source .venv/bin/activate ailleurs
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,ml]"
pip install semgrep           # baseline de l'étape 10
pytest
```

Matériel utilisé : RTX 3060 12 Go, Ryzen 5 5600, 32 Go de RAM.

## Reproduire les résultats

```bash
# Historique rejoué statiquement (un graphe par commit)
python -m scan_jepa.history repos data/history_val --repos <dépôts> --snapshot-every 1
python -m scan_jepa.commit_dataset data/history_val data/commit_ds/val
# Banc synthétique, plusieurs attaquants, ensemble de graines
python -m scan_jepa.commit_eval --ckpt runs/a/best.pt runs/b/best.pt runs/c/best.pt
# Vraie attaque : rang des commits malveillants connus
python -m scan_jepa.real_eval --ckpt runs/a/best.pt --attack 328c52da cf44e4b7 6e636819
# Étiquettes CVE / OSS-Fuzz et tête Deep SAD
python -m scan_jepa.labels && python -m scan_jepa.sad_eval
# Comparaison à Semgrep
python -m scan_jepa.semgrep_eval scores && python -m scan_jepa.semgrep_eval compare
```

## Modules principaux (`src/scan_jepa/`)

| Module | Rôle |
| --- | --- |
| `graph.py`, `extract_*.py`, `shell.py`, `references.py` | dépôt → graphe (analyse statique) |
| `features.py`, `code_embed.py` | features et embeddings UniXcoder (cache par SHA de blob) |
| `history.py` | rejeu de l'historique Git sans checkout |
| `commit_dataset.py`, `commit_jepa.py` | exemples par commit et JEPA de contexte (GNN + prédicteur) |
| `commit_eval.py`, `triage_eval.py`, `patchcore.py` | évaluation, attaquants, baseline PatchCore, bootstrap |
| `inject.py` | backdoors synthétiques |
| `real_eval.py` | vraies attaques (xz, php-src) |
| `labels.py`, `sad_head.py`, `sad_eval.py` | étiquettes CVE/OSS-Fuzz, tête Deep SAD, fusion |
| `semgrep_eval.py` | baselines Semgrep et « pouvoirs », recouvrement |

## Feuille de route

- [x] Extraction statique multi-langage, build et CI
- [x] JEPA de contexte sur graphe, conditionné par le message
- [x] Évaluation : banc synthétique, attaquants réaliste et adaptatif, vraies attaques
- [x] Semi-supervisé (Deep SAD sur CVE) et comparaison à Semgrep
- [ ] Corpus élargi d'incidents réels présents dans l'historique Git
- [ ] Injections écrites à l'aveugle (sans accès au détecteur)
- [ ] Baseline LLM relecteur et fusion
- [ ] Analyse des binaires et des sondes de compilation (CMake, autoconf)

## Licence

[PolyForm Noncommercial 1.0.0](LICENSE.md) : libre pour la recherche,
l'enseignement, l'étude personnelle et toute organisation non commerciale
(universités, organismes publics de recherche, associations). **Toute
utilisation commerciale est interdite** sans accord séparé avec l'auteur.

Copyright (c) 2026 Gauthier N.

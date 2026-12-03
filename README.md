# Scan-JEPA

**Repérer les commits suspects dans un dépôt Git, sans signature, en apprenant à
quoi ressemble un code « normal ».**

Scan-JEPA lit l'historique d'un dépôt et classe chaque commit du plus suspect au
moins suspect, pour orienter la relecture humaine. Il ne bloque rien : c'est un
outil de **tri**. La cible : les backdoors et les attaques en plusieurs étapes
comme celle de xz-utils (2024).

> Projet de recherche en cours. Les résultats sont **préliminaires** : peu de
> vraies attaques sont disponibles pour l'évaluation (voir [Limites](#limites)).

---

## En bref

- **L'idée** : transposer au code une méthode de vision par ordinateur (JEPA,
  apprentissage par prédiction dans un espace latent). On masque ce qu'un commit
  a modifié, on prédit ce qui « devrait » s'y trouver d'après le reste du dépôt,
  et on mesure l'écart.
- **Le résultat principal** : le JEPA et un analyseur statique classique
  (Semgrep) ne ratent pas les mêmes attaques. Sur 194 backdoors synthétiques, en
  relisant 10 % des commits, Semgrep en trouve **35 %**, le JEPA **83 %**, les
  deux combinés **97 %**.
- **Sur de vraies attaques** : la backdoor de php-src (2021) remonte dans les
  10 % de commits les plus suspects, alors que Semgrep ne signale rien. L'attaque
  xz-utils, elle, reste **largement ratée**.
- **Sécurité** : rien n'est jamais exécuté, l'analyse est entièrement statique.

---

## Principe

### L'analogie avec la vision

En détection d'anomalies industrielles, on montre à un modèle des milliers de
pièces saines. Face à une nouvelle pièce, il prédit à quoi devrait ressembler
chaque zone d'après son entourage : là où la réalité s'écarte de la prédiction,
il y a probablement un défaut.

Scan-JEPA applique la même logique à un dépôt de code :

| Vision | Scan-JEPA |
| --- | --- |
| image | dépôt Git, vu comme un graphe |
| pixels / patchs | fonctions, fichiers, étapes de build, binaires |
| voisinage spatial | appels, imports, inclusions, références entre fichiers |
| zone masquée | ce que le commit a modifié |
| défaut | modification qui ne colle pas au reste du dépôt |

### Le pipeline

1. **Extraction statique** du dépôt en graphe hétérogène :
   - nœuds : fonctions (Python, Rust, C/C++, shell), fichiers, étapes de build
     (Makefile, CMake, GitHub Actions, build.rs), binaires (taille, entropie),
     dépendances ;
   - arêtes : `contains`, `calls`, `imports`, `references`, `reads`/`writes`,
     `executes`, `depends_on`.
2. **Rejeu de l'historique** commit par commit, sans jamais extraire les fichiers
   sur le disque (`git cat-file` uniquement).
3. **Prédiction** : un réseau de graphes (GNN) encode le voisinage de la zone
   modifiée ; un prédicteur (transformer) prédit l'embedding du code ajouté
   (UniXcoder, gelé). Comme en I-JEPA, on prédit le **sens** du code, pas son
   texte exact.
4. **Intention** : la même prédiction est faite avec et sans le message du
   commit. Un message qui rend le code *plus* surprenant (« Fix typo » qui ajoute
   un `eval`) est un signal.
5. **Score** : l'écart prédiction ↔ réalité, calibré par taille de commit et
   combiné avec une baseline de nouveauté (plus proche voisin, type PatchCore).

Le modèle est entraîné **uniquement sur des dépôts sains**.

---

## Démarche

Le projet a avancé par petites étapes, chacune évaluée avant de passer à la
suivante. Les échecs ont autant orienté la suite que les réussites.

### 1. Construire la représentation (étapes 1 à 5)

- Extraction des fonctions et des appels en Python (`ast`), puis Rust et C/C++
  (tree-sitter), puis les fichiers de build et de CI.
- Ajout des liens entre fichiers (imports, chemins cités) et des binaires.
- Export vers PyTorch Geometric, puis rejeu de l'historique Git : un graphe par
  commit, mis à jour de façon incrémentale.

### 2. Un premier JEPA et un banc d'évaluation (étapes 6 et 7)

- Premier JEPA sur le graphe entier, par masquage de nœuds, entraîné sur des
  dépôts sains.
- Banc d'évaluation : **injection de backdoors synthétiques** (11 gabarits :
  exécution de commande, exfiltration, `dlopen`, workflows CI piégés, imitations
  de xz…) dans 5 dépôts de validation, comparées à de **vrais commits sains**.
- Mesure retenue : combien de fausses alertes faut-il accepter pour attraper 90 %
  des backdoors.

### 3. Un JEPA centré sur le commit (étape 8)

- Le modèle prédit maintenant le contenu ajouté par un commit à partir de son
  contexte (boules de 2^k nœuds autour de la modification).
- **Leçon 1 — bien prédire ne suffit pas à bien détecter.** Le contexte améliore
  nettement la prédiction, mais le JEPA seul détecte moins bien qu'une simple
  baseline de nouveauté (55 % de fausses alertes contre 27 %).
- **Ajout de l'intention** (le message du commit). Contre un attaquant
  « réaliste » qui réutilise le message d'un vrai commit, les fausses alertes
  tombent à 16 % (écart significatif, IC95 [−21 %, −2 %], ensemble de 3 graines).
- **Leçon 2 — un attaquant adaptatif annule ce gain.** S'il choisit, avec accès
  au modèle, le message le moins suspect parmi 8, l'avantage n'est plus
  significatif.

### 4. Confrontation à une vraie attaque (xz-utils)

- Rejeu de l'historique réel de xz jusqu'à la découverte de l'attaque.
- **Échec** : les commits de l'attaquant ne ressortent pas. Le sabotage tient en
  un seul caractère dans un fichier CMake, et la charge est cachée dans des
  binaires de test.
- Un bug a été trouvé au passage : les fichiers `CMakeLists.txt` étaient filtrés
  comme de la documentation. Il est corrigé.
- **Leçon 3 — une bonne attaque vise la surprise minimale.** « Surprenant » et
  « malveillant » ne sont pas la même chose.

### 5. Apprendre ce qui est dangereux (étape 9)

- Ajout d'une tête **semi-supervisée** (Deep SAD) sur le JEPA gelé, entraînée sur
  des commits ayant introduit une vulnérabilité connue (CVE de curl, bugs
  OSS-Fuzz), avec des commits témoins de la même époque.
- Les backdoors synthétiques servent de **témoin** pour détecter un raccourci.
- **Leçon 4 — les CVE apprennent les bugs, pas les backdoors.** La tête repère
  mieux les vulnérabilités, mais devient aveugle aux backdoors synthétiques. En
  la **fusionnant** avec le JEPA, on garde l'essentiel des deux.

### 6. Comparaison aux outils existants (étape 10)

- Comparaison à **Semgrep** (865 règles publiques) et à un détecteur simple de
  « pouvoirs » (exécution, réseau, `eval`…), sur exactement les mêmes commits.
- **Leçon 5 — le JEPA est complémentaire des outils à règles.** Il trouve des
  attaques qu'ils ratent (scripts piégés, imitations de xz, décodage puis
  exécution), et inversement (workflows CI dangereux).

---

## Résultats

Convention : un relecteur lit les x % de commits les plus suspects. Tout commit
sain lu est une fausse alerte.

### Backdoors synthétiques

194 backdoors, 317 commits sains récents, attaquant « réaliste ». Part des
backdoors détectées selon la part de commits sains relus :

| Score | 1 % | 5 % | **10 %** | 20 % |
| --- | --- | --- | --- | --- |
| Semgrep | 5 % | 35 % | **35 %** | 35 % |
| « Pouvoirs » (expressions régulières) | 7 % | 46 % | **61 %** | 79 % |
| JEPA (ensemble de 3 graines) | 26 % | 66 % | **83 %** | 91 % |
| **Fusion Semgrep + JEPA** | 45 % | 78 % | **97 %** | 99,5 % |

Qui détecte quoi (à 10 %) :

| Détecté par | Backdoors | Exemples |
| --- | --- | --- |
| les deux | 120 | exécution de commande, exfiltration, Makefile piégé |
| **JEPA seul** | **41** | scripts piégés, imitations de xz, décodage + exécution |
| outils seuls | 31 | workflows GitHub Actions dangereux |
| aucun | 2 | |

### Vraies attaques

Rang du commit malveillant parmi les commits récents de son dépôt
(1 = le plus suspect) :

| Commit | Semgrep | JEPA |
| --- | --- | --- |
| php-src 2021 — backdoor « zerodium » | aucune alerte | **4 / 39** |
| php-src 2021 — ré-application | aucune alerte | 11 / 39 |
| xz-utils 2024 — ajout des fichiers de test piégés | aucune alerte | 38 / 200 |
| xz-utils 2024 — sabotage Landlock (un « . » dans CMake) | aucune alerte | 143 / 200 |
| xz-utils 2024 — mise à jour des binaires piégés | non analysable | non analysable |

### Vulnérabilités réelles

Commits ayant introduit une vulnérabilité (CVE de curl et bugs OSS-Fuzz de nDPI,
mruby, OpenSC, libxml2), comparés à des commits témoins de la même époque.
AUC : 0,5 = hasard, 1 = parfait.

| Score | 5 dépôts | curl seul |
| --- | --- | --- |
| Taille du commit (référence) | 0,57 | 0,59 |
| Semgrep | 0,53 | 0,56 |
| JEPA | 0,60 | 0,68 |
| Fusion JEPA + tête supervisée | 0,66 | 0,77 |

---

## Limites

- **Banc synthétique circulaire** : les backdoors injectées et le détecteur ont
  été conçus dans le même projet. Les chiffres synthétiques sont donc optimistes.
- **Très peu de vraies attaques** : 2 attaques, 5 commits. Aucune conclusion
  statistique n'est possible sur les vraies backdoors.
- **Angles morts** : contenu des binaires, changements d'un caractère, écarts
  entre l'archive de release et le dépôt Git (cœur de l'attaque xz).
- **Baselines manquantes** : pas encore de comparaison à un LLM relecteur.
  CodeQL est exclu pour le C, car il exige de compiler (donc d'exécuter le build
  des dépôts analysés).
- Le détecteur de « pouvoirs » a été écrit en connaissant les vraies attaques :
  ses rangs sur xz et php-src ne sont pas rapportés comme résultat.

## Prochaines étapes

- [ ] Corpus élargi d'incidents réels présents dans l'historique Git
- [ ] Backdoors écrites à l'aveugle, sans accès au détecteur
- [ ] Baseline LLM relecteur, et sa fusion avec le JEPA
- [ ] Analyse des binaires et des sondes de compilation (CMake, autoconf)

---

## Sécurité

Les dépôts analysés peuvent être malveillants : **rien n'est jamais exécuté**.

- Analyse purement statique (`ast`, tree-sitter, Semgrep en lecture seule).
- Historique lu par `git cat-file` : aucun checkout ; hooks, filtres, textconv et
  fsmonitor désactivés.
- Dépôts analysés rangés dans `repos/`, jamais dans `tests/`.
- Modèles chargés en safetensors, sans `trust_remote_code`.

## Installation

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows ; source .venv/bin/activate ailleurs
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,ml]"
pip install semgrep           # uniquement pour la comparaison de l'étape 10
pytest
```

Matériel utilisé : RTX 3060 12 Go, Ryzen 5 5600, 32 Go de RAM.

## Reproduire les résultats

```bash
# 1. Rejouer un historique (un graphe par commit), puis construire les exemples
python -m scan_jepa.history repos data/history_val --repos <dépôts> --snapshot-every 1
python -m scan_jepa.commit_dataset data/history_val data/commit_ds/val

# 2. Banc synthétique : attaquants aléatoire, réaliste et adaptatif
python -m scan_jepa.commit_eval --ckpt runs/a/best.pt runs/b/best.pt runs/c/best.pt

# 3. Vraie attaque : rang des commits malveillants connus
python -m scan_jepa.real_eval --ckpt runs/a/best.pt --attack 328c52da cf44e4b7 6e636819

# 4. Étiquettes CVE / OSS-Fuzz, tête supervisée et fusion
python -m scan_jepa.labels
python -m scan_jepa.sad_eval

# 5. Comparaison à Semgrep
python -m scan_jepa.semgrep_eval scores
python -m scan_jepa.semgrep_eval compare
```

## Organisation du code (`src/scan_jepa/`)

| Module | Rôle |
| --- | --- |
| `graph.py`, `extract_*.py`, `shell.py`, `references.py` | dépôt → graphe (analyse statique) |
| `features.py`, `code_embed.py` | features et embeddings de code (cache par SHA de blob) |
| `history.py` | rejeu de l'historique Git sans checkout |
| `commit_dataset.py`, `commit_jepa.py` | exemples par commit et JEPA de contexte |
| `commit_eval.py`, `triage_eval.py`, `patchcore.py` | évaluation, attaquants, baseline de nouveauté |
| `inject.py` | backdoors synthétiques |
| `real_eval.py` | vraies attaques (xz-utils, php-src) |
| `labels.py`, `sad_head.py`, `sad_eval.py` | étiquettes CVE, tête semi-supervisée, fusion |
| `semgrep_eval.py` | comparaison à Semgrep et aux « pouvoirs » |

Chaque module a ses tests dans `tests/` (195 tests).

## Méthode de travail

Conception, choix expérimentaux et analyse des résultats : Gauthier N.
L'implémentation a été réalisée avec l'assistance de
[Claude Code](https://claude.com/claude-code) ; les commits concernés le
mentionnent.

## Licence

[PolyForm Noncommercial 1.0.0](LICENSE.md) : libre pour la recherche,
l'enseignement, l'étude personnelle et toute organisation non commerciale
(universités, organismes publics de recherche, associations). **Toute
utilisation commerciale est interdite** sans accord séparé avec l'auteur.

Copyright (c) 2026 Gauthier N.

# P01 — Vision Edge temps réel : CPU vs GPU

| | |
| --- | --- |
| Cours | Architectures de l'IA — ESEO Paris-Vélizy, 5e année, parcours Data & IA, 2026-2027 |
| Sujet | **P01 (P1 dans le guide du projet final) — Vision Edge temps réel : CPU vs GPU** |
| Étudiant | **Clément Vongsanga** — projet réalisé **seul** (pas de binôme) |
| Version de remise | Tag `v1.0-rendu` ; le SHA du commit correspondant est indiqué lors du dépôt sur Moodle |

## En bref

**Ce que fait le projet :** il classe des images CIFAR-10 (10 classes, 32×32) avec le même modèle sur CPU puis sur GPU, et mesure la latence, le débit et la mémoire des deux pour savoir quand le GPU vaut vraiment la peine.

**Question traitée :** à partir de quelle charge de calcul un GPU devient-il réellement pertinent pour classer des images, et pourquoi ?

**Réponse courte :** sur la machine de mesure, le GPU devient plus rapide à partir d'un batch de 8 images pour un petit CNN, et dès la première image pour ResNet-18. Pour le cas temps réel visé (une image à la fois), l'architecture retenue est le **petit CNN sur CPU** : toutes ses cibles sont atteintes, et le GPU n'y apporte rien (speedup de 0,73 dans l'étude, de 1,22 au benchmark réduit : un écart sous la précision des mesures). Détails : [Décision](#11-décision-darchitecture).

**Essayer en quelques minutes** (après avoir installé PyTorch, voir la [section 4](#4-installation-et-reproduction)) :

```bash
pip install -r requirements.txt && pip install -e .   # installer le projet
pytest                                                # lancer les tests
python -m app.predict examples/cat.png                # classer une image : classe, confiance, latence
```

**Où trouver quoi :** l'étude complète est dans `P01_cpu_vs_gpu.ipynb`, les mesures et les figures dans `results/`, et le code de déploiement dans `src/p01/` et `app/`.

## Sommaire

1. [Cahier des charges (G0)](#1-cahier-des-charges-g0)
2. [Architecture](#2-architecture)
3. [Données et modèles (G1)](#3-données-et-modèles-g1)
4. [Installation et reproduction](#4-installation-et-reproduction)
5. [Protocole de mesure (G2)](#5-protocole-de-mesure-g2)
6. [Résultats et comparaison CPU/GPU (G2, G3)](#6-résultats-et-comparaison-cpugpu-g2-g3)
7. [Déploiement (G4)](#7-déploiement-g4)
8. [Monitoring (G5)](#8-monitoring-g5)
9. [Tableau KPI final](#9-tableau-kpi-final)
10. [Gates de validation G0 à G6](#10-gates-de-validation-g0-à-g6)
11. [Décision d'architecture](#11-décision-darchitecture)
12. [Limites](#12-limites)
13. [Contributions et usage de l'IA](#13-contributions-et-usage-de-lia)
14. [Références et licences](#14-références-et-licences)

## 1. Cahier des charges (G0)

| Élément | Définition |
| --- | --- |
| Utilisateur | Intégrateur d'un système de vision embarqué (caméra industrielle, robot, borne) qui doit choisir le matériel d'inférence |
| Entrée | Une image couleur 32×32 (format CIFAR-10, `uint8` RGB), une par requête dans le cas temps réel, ou un lot d'images dans le cas différé |
| Sortie | La classe prédite parmi 10 (nom et indice), la confiance associée et la latence de la requête |
| Usage | Classification temps réel d'un flux caméra (une image à la fois) ; traitement par lots étudié comme alternative |
| Contraintes | Matériel local (pas de Cloud payant), précision FP32, même modèle et mêmes données sur CPU et GPU |

**Cibles chiffrées.** Les deux premières ont été fixées avant toute mesure, dans le notebook (section 1) et dans `ProjectConfig` : commit `33cc777` du 11/11/2026 à 13h22, antérieur au commit des résultats `6f3b562` (11/11/2026 à 14h58). Les quatre suivantes ont été **ajoutées le 15/12/2026, après la mesure**, pour couvrir la qualité, le débit, la mémoire et les erreurs comme le demande le guide du projet final. Elles sont indiquées comme telles et n'ont pas été choisies pour être atteintes : la cible mémoire n'est d'ailleurs pas atteinte par la variante GPU.

| KPI | Unité / périmètre | Cible | Fixée le | Justification |
| --- | --- | --- | --- | --- |
| Latence p95 | ms, bout en bout, batch 1 | < 50 | 11/11/2026 | Seuil du TD1 ; laisse de la marge pour un flux à 20 images/s |
| Taille de l'artefact | Mo (1 Mo = 1 024² octets), fichier `.pt` FP32 | < 10 | 11/11/2026 | Seuil du TD1 ; cible Edge à stockage limité |
| Qualité | Accuracy top-1 sur les 10 000 images de test CIFAR-10 | ≥ 75 % | 15/12/2026, après mesure | Niveau d'un petit CNN correct sur CIFAR-10 ; en dessous le système n'est pas utile |
| Débit | images/s à batch 1 | ≥ 30 | 15/12/2026, après mesure | Fréquence d'une caméra standard (30 images/s) |
| Mémoire pic | Mio, RSS du processus Python complet | ≤ 2 048 | 15/12/2026, après mesure | Budget d'une petite carte Edge avec 4 Go de RAM partagée avec le reste du système |
| Erreurs de service | % de requêtes en échec, flux nominal | ≤ 1 % | 15/12/2026, après mesure | Fiabilité minimale d'un service |

## 2. Architecture

### Schéma logique

```mermaid
flowchart LR
    A[Images CIFAR-10<br/>uint8] --> B[Prétraitement<br/>CPU]
    B --> C{Matériel}
    C -->|CPU| D[Modèle]
    C -->|transfert aller| E[Modèle sur GPU]
    E -->|transfert retour| F[Prédiction]
    D --> F
    F --> G[Mesures<br/>latence, throughput, mémoire]
```

### Schéma matériel de la machine de mesure

```mermaid
flowchart LR
    subgraph HOST["PC portable — Intel Core Ultra 9 185H, 31,4 Go de RAM"]
        RAM[(RAM<br/>images uint8,<br/>tenseurs prétraités,<br/>poids pour le CPU)]
        CPU[CPU hybride<br/>16 cœurs physiques, 22 logiques<br/>16 threads PyTorch<br/>prétraitement + inférence CPU]
        RAM <--> CPU
    end
    subgraph DEV["NVIDIA GeForce RTX 4060 Laptop GPU"]
        VRAM[(VRAM 8 Go<br/>poids + batch + activations)]
        SM[Milliers de cœurs CUDA<br/>passe avant en parallèle]
        VRAM <--> SM
    end
    RAM -->|PCIe : transfert aller du batch| VRAM
    VRAM -->|PCIe : transfert retour des classes| RAM
```

Le prétraitement s'exécute toujours sur le CPU ; seul le GPU paie les deux transferts PCIe et le coût de lancement de ses noyaux. C'est ce coût fixe qui explique que le GPU perde à batch 1 avec un petit modèle (section 8.2 du notebook).

### Architecture de déploiement retenue

```mermaid
flowchart LR
    A[Caméra / images] --> B[Prétraitement<br/>CPU]
    B --> C{Mode de service}
    C -->|temps réel<br/>batch 1| D[small_cnn sur CPU]
    C -->|traitement par lots<br/>batch 8 et plus| E[Modèle sur GPU]
    D --> F[Prédiction]
    E --> F
    F --> G[CLI / service]
    G --> H[Monitoring<br/>latence, débit, erreurs, dérive]
```

### Choix Edge, Cloud et FPGA

- **Edge plutôt que Cloud.** L'inférence d'une image prend moins de 1 ms sur CPU ; un aller-retour réseau vers le Cloud coûterait typiquement plusieurs dizaines de millisecondes (ordre de grandeur, non mesuré ici) et ferait dépendre la caméra d'une connexion. Le modèle retenu tient en 2,37 Mo : rien ne justifie de le déporter.
- **CPU plutôt que GPU pour le temps réel.** Le GPU est plus lent à batch 1 pour ce modèle (speedup 0,73) ; il ne se justifie que pour du traitement par lots (section 6).
- **FPGA non retenu.** Le cours le présente comme une option pour une latence déterministe à faible consommation. Ici, la latence est déjà 50 fois sous la cible avec un CPU généraliste, aucune carte FPGA n'était disponible, et le guide ne l'impose pas. Il reste une piste si la consommation devenait la contrainte dominante (section 12).

**Budget de calcul du cas retenu.** `small_cnn` demande 10,8 M de MACs par image ; à 30 images/s, cela représente 0,33 G MACs/s, soit environ 0,65 GFLOP/s, quand le CPU en fournit environ 26 GFLOP/s à batch 1 sur ce modèle (section 8.2 du notebook). **Budget mémoire :** 2,37 Mo de poids FP32 ; le reste de l'empreinte du processus (environ 1,8 Gio) vient de l'interpréteur, des bibliothèques et du dataset chargé.

## 3. Données et modèles (G1)

| Sujet | Décision | Raison |
| --- | --- | --- |
| Dataset | CIFAR-10 (50 000 images d'entraînement, 10 000 de test, 32×32 RGB, 10 classes), téléchargé par `torchvision` | Léger, cité par le sujet, assez riche pour un CNN |
| Séparation | Jeu de test officiel, jamais vu à l'entraînement ; toutes les mesures et l'accuracy l'utilisent | Évaluation non biaisée |
| Modèle de base | Petit CNN, 620 362 paramètres | Baseline simple et interprétable |
| Variante | ResNet-18 adapté au 32×32, 11 173 962 paramètres | Montre que le seuil de rentabilité du GPU dépend de la charge de calcul |
| Framework | PyTorch | Choix explicite du matériel, synchronisation et mémoire GPU mesurables |
| Format de l'artefact | `state_dict` PyTorch FP32 dans un fichier `.pt` (`artifacts/<modèle>_cifar10.pt`) | Format natif, rechargé à l'identique sur CPU et GPU |
| Précision numérique | FP32 | Une seule variable change entre les mesures : le matériel |
| Graine | 42, pour Python, NumPy et PyTorch | Entraînement et ordre des données reproductibles |

Les poids de `small_cnn`, modèle retenu, sont publiés dans `artifacts/small_cnn_cifar10.pt` (2,37 Mo) pour que la CLI fonctionne sans réentraînement. Ceux de `resnet18` (42,7 Mo) sont régénérés par le notebook.

## 4. Installation et reproduction

Testé avec Python 3.14 (exécution de référence, Windows 11) et Python 3.13 (tests, Linux sans GPU).

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate
source .venv/bin/activate
```

Installer d'abord PyTorch **avec le support CUDA** à l'aide de la commande du sélecteur officiel, qui dépend du système et de la version de CUDA : <https://pytorch.org/get-started/locally/>. Un simple `pip install torch` peut fournir une version sans GPU. Installer ensuite le reste et le paquet du projet :

```bash
pip install -r requirements.txt
pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### Démonstration rapide (quelques minutes, depuis un environnement propre)

| Étape | Commande | Résultat attendu |
| --- | --- | --- |
| Tests nominal et erreur | `pytest` | 28 tests passent (1 test ignoré selon la présence d'un GPU) |
| Prédiction sur une image | `python -m app.predict examples/cat.png` | Classe, confiance et latence |
| Prédiction en JSON | `python -m app.predict examples/cat.png examples/ship.png --json` | Un document JSON avec une prédiction par image |
| Benchmark réduit | `python scripts/benchmark_quick.py` | `results/quick_benchmark.csv` : batchs 1, 8, 32, 30 mesures chacun, CPU et GPU si disponible |
| Scénario de monitoring | `python scripts/monitor.py` | `results/monitoring_log.csv`, `results/monitoring_summary.csv`, `results/figures/monitoring.png` |

**Instructions testées** le 15/12/2026 sur la machine de mesure (Windows 11, GPU) et le 16/12/2026 sur un clone neuf du tag, dans un environnement vierge (Linux, Python 3.13, sans GPU) : tests, CLI et benchmark réduit fonctionnent sans réentraînement.

`examples/` contient une image de test CIFAR-10 par classe, exportée par `python scripts/export_examples.py`. `scripts/monitor.py` télécharge CIFAR-10 dans `data/` s'il est absent.

### Étude complète

```bash
jupyter lab P01_cpu_vs_gpu.ipynb
```

Puis « Restart Kernel and Run All Cells ». Sur un PC portable : brancher le secteur, activer le mode performance et fermer les autres applications.

- Première exécution : téléchargement de CIFAR-10 et entraînement des deux modèles (environ 7 minutes sur la RTX 4060). Les poids sont ensuite rechargés depuis `artifacts/`.
- Sans GPU, le notebook produit la baseline CPU ; les sections de comparaison sont ignorées.
- Sur Google Colab : importer le notebook, choisir un runtime GPU, exécuter toutes les cellules.

### Organisation du dépôt

| Élément | Rôle |
| --- | --- |
| `P01_cpu_vs_gpu.ipynb` | Étude complète : données, modèles, entraînement, balayage CPU/GPU, résultats, analyse |
| `src/p01/` | Pipeline réutilisable : modèles, prétraitement, inférence, indicateurs de monitoring |
| `app/predict.py` | Interface en ligne de commande |
| `scripts/` | Benchmark réduit, scénario de monitoring, export des images d'exemple |
| `tests/` | Tests nominal et erreur du pipeline, de la CLI et du monitoring |
| `results/` | Mesures brutes, tableaux, figures, environnement de mesure |
| `artifacts/small_cnn_cifar10.pt` | Poids du modèle retenu |
| `examples/` | Images de démonstration |

Les définitions des modèles et du prétraitement existent dans le notebook et dans `src/p01/` : le notebook reste autonome pour l'étude, le paquet sert au déploiement. `tests/test_models.py` vérifie que les deux définitions restent identiques.

## 5. Protocole de mesure (G2)

- Deux périmètres par configuration : **modèle seul** (batch déjà sur le matériel) et **bout en bout** (prétraitement, transfert aller, passe avant, transfert retour).
- Passes d'échauffement non enregistrées (3 à 10 selon un budget de 2 s), puis 20 à 200 mesures par configuration selon un budget de 10 s.
- **Nombre de mesures.** Le balayage complet est exécuté deux fois, donc chaque configuration totalise au moins 40 mesures chronométrées, au-dessus du minimum de 30 du guide. Les configurations les plus lourdes (`resnet18` sur CPU, batchs 128 à 1 024, jusqu'à 2,8 s par batch) sont celles qui en ont le moins.
- `torch.cuda.synchronize()` avant chaque lecture du chronomètre.
- Mêmes poids, mêmes images et même code sur CPU et GPU ; accord des prédictions vérifié avant le balayage (100 % sur 2 000 images de test pour les deux modèles).
- Statistiques rapportées : médiane (p50), p95, moyenne, débit = images traitées / temps moyen d'un batch. La mémoire CPU est le RSS du processus, la mémoire GPU le pic de `torch.cuda.max_memory_allocated`.
- Machine, versions et précision enregistrées dans [`results/environment.json`](results/environment.json) ; tous les paramètres sont dans la classe `ProjectConfig` du notebook.

**Environnement de l'exécution de référence (11/11/2026) :** PC portable Asus ROG Zephyrus G16, Intel Core Ultra 9 185H, NVIDIA GeForce RTX 4060 Laptop GPU (8 Go), 31,4 Go de RAM, Windows 11, Python 3.14.3, PyTorch 2.15.0, torchvision 0.29.2, CUDA 13.2, FP32, secteur branché et mode performance.

## 6. Résultats et comparaison CPU/GPU (G2, G3)

La « solution optimisée » étudiée est le passage au GPU combiné au batching, comparé à la baseline CPU sur la même tâche, le même jeu de test et le même modèle.

| | `small_cnn` | `resnet18` |
| --- | --- | --- |
| Paramètres | 620 362 | 11 173 962 |
| MACs par image | 10,8 M | 555,4 M |
| Taille du fichier FP32 | 2,37 Mo | 42,70 Mo |
| Accuracy de test | 78,05 % | 85,15 % |

**Latence de bout en bout, médiane / p95 (ms par batch)** — extrait de [`results/benchmark_summary.csv`](results/benchmark_summary.csv) :

| Batch | `small_cnn` CPU | `small_cnn` GPU | `resnet18` CPU | `resnet18` GPU |
| --- | --- | --- | --- | --- |
| 1 | 0,56 / 0,98 | 0,75 / 1,28 | 5,55 / 7,25 | 3,10 / 5,68 |
| 8 | 1,60 / 1,94 | 0,79 / 1,40 | 22,18 / 23,75 | 2,98 / 5,39 |
| 32 | 4,03 / 4,69 | 1,30 / 1,63 | 86,52 / 96,89 | 4,96 / 5,37 |
| 128 | 15,24 / 18,89 | 1,26 / 1,82 | 377,87 / 391,26 | 20,93 / 21,47 |

**Speedup et seuil de rentabilité du GPU** — [`results/comparison_cpu_gpu.csv`](results/comparison_cpu_gpu.csv), [`results/crossover.csv`](results/crossover.csv) :

| | `small_cnn` | `resnet18` |
| --- | --- | --- |
| Speedup à batch 1 (bout en bout) | 0,73 | 1,58 |
| Batch size à partir duquel le GPU est plus rapide | 8 | 1 |
| Speedup maximal (bout en bout) | 11,3 au batch 128 | 18,3 au batch 128 |
| Débit maximal GPU | 92 999 images/s (batch 128) | 6 234 images/s (batch 32) |

![Speedup CPU/GPU selon le batch size](results/figures/speedup.png)

Autres figures : [latence par batch](results/figures/latency_per_batch.png), [latence par image](results/figures/latency_per_image.png), [débit](results/figures/throughput.png), [décomposition des temps](results/figures/stage_breakdown.png).

**Benchmark réduit du 15/12/2026** ([`results/quick_benchmark.csv`](results/quick_benchmark.csv), `small_cnn`, pipeline de déploiement, 30 mesures) :

| Batch | CPU médiane / p95 (ms) | GPU médiane / p95 (ms) | Speedup (moyennes) |
| --- | --- | --- | --- |
| 1 | 0,84 / 1,19 | 0,67 / 1,40 | 1,22 |
| 8 | 2,13 / 3,12 | 0,85 / 1,28 | 2,44 |
| 32 | 3,43 / 4,12 | 1,28 / 1,54 | 2,59 |

Il confirme l'ordre de grandeur des latences mais **pas** le désavantage du GPU à batch 1 : cette fois le GPU est légèrement plus rapide (×1,22 contre ×0,73 dans l'étude). Les deux mesures diffèrent par leur périmètre (le pipeline calcule en plus un softmax, et les images sont aléatoires) et surtout par leur instabilité : à moins d'une milliseconde, l'écart entre CPU et GPU est du même ordre que la variabilité déjà constatée entre les deux passages du balayage (section 12). La conclusion robuste reste qu'à batch 1, CPU et GPU sont équivalents pour ce modèle, et que le GPU ne prend un net avantage qu'à partir d'environ 8 images.

**Goulot d'étranglement.** Sur CPU, la passe avant représente plus de 91 % du temps : le système est limité par le calcul. Sur GPU à batch 1, c'est le coût fixe de lancement des noyaux qui domine. Avec `small_cnn` à grand batch sur GPU, le prétraitement CPU et les transferts atteignent 41 % du temps : le goulot sort du modèle. Analyse détaillée, débit effectif en GFLOP/s et lecture roofline : sections 8.2 et 8.3 du notebook.

**Gains et pertes.** Le GPU multiplie le débit de `small_cnn` par 11 au batch 128, mais seulement si l'on accepte d'attendre 128 images : avec une caméra à 30 images/s, même un batch de 8 ajoute jusqu'à 233 ms d'attente, plus de quatre fois la contrainte de 50 ms. `resnet18` gagne 7,1 points d'accuracy mais pèse 18 fois plus et dépasse la limite de 10 Mo.

## 7. Déploiement (G4)

Le pipeline de `src/p01/pipeline.py` sépare les quatre étapes de l'architecture :

| Étape | Code | Rôle |
| --- | --- | --- |
| Chargement | `InferencePipeline.from_checkpoint` | Construit le modèle, charge les poids, vérifie le matériel demandé (une seule fois) |
| Prétraitement | `p01.preprocessing.validate_raw_batch`, `preprocess_batch` | Valide l'entrée, normalise en float32 NCHW sur CPU |
| Inférence | `InferencePipeline.predict` | Transfert éventuel vers le GPU, passe avant, softmax |
| Post-traitement | `InferencePipeline.predict` | Classe, nom de classe, confiance, latence par étape |

**Interface.** La CLI `python -m app.predict` prend un ou plusieurs fichiers image et renvoie classe, confiance et latence, en texte ou en JSON. Codes de sortie : 0 succès, 2 entrée invalide, 3 problème de modèle ou de matériel.

```text
$ python -m app.predict examples/cat.png --json        (sortie réelle du 15/12/2026, Windows)
{
  "model": "small_cnn",
  "device": "cpu",
  "latency_ms": {
    "preprocess": 0.35199999911128543,
    "inference": 2.384299998084316,
    "postprocess": 0.08850000085658394,
    "total": 2.8247999980521854
  },
  "predictions": [
    {
      "image": "examples\\cat.png",
      "class": "cat",
      "class_index": 3,
      "confidence": 0.8327059149742126
    }
  ]
}

$ python -m app.predict absent.png
Entrée invalide : Image file not found: absent.png        (code de sortie 2)
```

**Tests** (`pytest`, dossier `tests/`) : test nominal (une image → une classe valide, batch de 8 → 8 prédictions, déterminisme), tests d'erreur (taille, type, batch vide, format canal en premier, fichier absent ou illisible, poids absents ou d'un autre modèle, GPU demandé sans GPU), test d'accord CPU/GPU quand un GPU est présent, et cohérence des modèles avec le notebook.

**Temps réel ou lots, Edge ou Cloud.** Service en temps réel, une image par requête, sur CPU en Edge ; le mode par lots sur GPU est réservé aux traitements différés ou à l'agrégation de plusieurs flux (section 2). Un conteneur n'a pas été jugé nécessaire : le guide le rend facultatif et l'environnement est entièrement décrit par `requirements.txt` et `pyproject.toml`.

## 8. Monitoring (G5)

`scripts/monitor.py` sert des images de test CIFAR-10 une par une avec l'architecture retenue (`small_cnn`, CPU, batch 1), journalise chaque requête et calcule les indicateurs par phase. Chaque phase utilise des images différentes ; la première sert de référence.

| Phase | Ce qui est provoqué | Anomalie attendue |
| --- | --- | --- |
| `reference` | Rien (500 images propres) | Définit la distribution de référence |
| `nominal` | Rien (500 autres images propres) | Aucune alerte |
| `drift_simulated` | **Dérive simulée** : luminosité × 0,4 et bruit gaussien d'écart-type 25 | Baisse de confiance et déplacement des classes prédites |
| `cpu_contention` | Un processus de calcul parasite par cœur logique pendant la phase | Latence p95 au-dessus des seuils |
| `invalid_inputs` | 5 % de requêtes malformées (image tronquée) | Taux d'erreurs au-dessus de 1 % |

**Indicateurs et seuils** (définis dans `src/p01/monitoring.py`, dérivés des mesures de référence) :

| Indicateur | Seuil | Action proposée |
| --- | --- | --- |
| Latence p95 | Avertissement > 5 ms, alerte > 50 ms | Identifier la charge concurrente ou le bridage thermique ; au-delà de 50 ms, délester ou basculer en lots sur GPU |
| Taux d'erreurs | Alerte > 1 % | Rejeter et journaliser les entrées invalides, vérifier la source |
| Baisse de la confiance moyenne | Alerte > 0,10 par rapport à la référence | Collecter et annoter un échantillon, réévaluer l'accuracy, réentraîner si besoin |
| Déplacement des classes prédites | Distance de variation totale > 0,15 | Vérifier la scène et la caméra, comparer à un échantillon annoté |
| Débit, mémoire du processus | Suivis, sans seuil d'alerte dans ce scénario | Anticiper la saturation et les fuites mémoire |

**Résultats** (exécution du 15/12/2026 sur la machine de mesure, secteur branché, mode performance) — [`results/monitoring_summary.csv`](results/monitoring_summary.csv), journal brut [`results/monitoring_log.csv`](results/monitoring_log.csv) :

| Phase | Latence p50 / p95 (ms) | Erreurs | Confiance moyenne | Déplacement des classes (TVD) | Alerte levée |
| --- | --- | --- | --- | --- | --- |
| `reference` | 0,61 / 1,05 | 0 % | 0,770 | 0 (référence) | Aucune |
| `nominal` | 0,48 / 0,68 | 0 % | 0,790 | 0,068 | Aucune |
| `drift_simulated` | 0,54 / 0,75 | 0 % | 0,808 | **0,774** | Déplacement des classes |
| `cpu_contention` | 0,85 / **62,08** | 0 % | 0,793 | 0,078 | Latence p95 > 50 ms |
| `invalid_inputs` | 0,37 / 0,65 | **5,2 %** | 0,775 | 0,049 | Taux d'erreurs |

![Scénario de monitoring](results/figures/monitoring.png)

Chaque anomalie provoquée lève l'alerte qui la concerne, et seulement celle-là ; la phase nominale n'en lève aucune.

- **La dérive se voit dans les classes, pas dans la confiance.** Sur les images assombries et bruitées, le modèle classe 85 % des images en `frog` (423 sur 500), et sa confiance moyenne *augmente* (0,808 contre 0,770). L'hypothèse d'une baisse de confiance est donc fausse ici : un modèle peut se tromper avec assurance. La confiance seule ne suffit pas à détecter une dérive ; le suivi de la distribution des classes prédites est indispensable.
- **La contention CPU agit par pics.** 77 requêtes sur 500 dépassent 5 ms (maximum 393 ms), concentrées sur les 320 premières requêtes de la phase ; la médiane reste à 0,85 ms. Le p95 (62 ms) viole bien la contrainte de 50 ms. La cause de la concentration des pics (démarrage des processus parasites, ordonnanceur Windows sur un processeur hybride) n'a pas été établie.
- **Requêtes invalides** : 26 requêtes malformées sur 500 sont rejetées proprement (`InvalidInputError`) sans interrompre le service ; le taux de 5,2 % dépasse le seuil de 1 %.

**Faux positifs.** Le seuil de 0,15 sur le déplacement des classes est évalué sur des fenêtres de 500 requêtes. Sur une fenêtre glissante de 100 requêtes (graphique du bas), le seul bruit d'échantillonnage le dépasse sur 20 % des positions de la phase nominale (maximum 0,21) : en production, il faudrait soit des fenêtres plus longues, soit un seuil plus élevé, au prix d'une détection plus tardive.

Limites : la dérive est simulée sur des images CIFAR-10 dégradées, pas observée sur un flux réel ; les seuils sont des propositions à calibrer sur un flux de production.

## 9. Tableau KPI final

Configurations comparées, toutes en bout en bout à batch 1 (cas temps réel) : **baseline retenue** `small_cnn` sur CPU, **variante** `small_cnn` sur GPU, **alternative** `resnet18` sur GPU.

| KPI | Cible | Baseline `small_cnn` CPU | Variante `small_cnn` GPU | Alternative `resnet18` GPU | Statut baseline | Preuve | Type |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Accuracy de test | ≥ 75 % | 78,05 % | 78,05 % (mêmes poids, accord CPU/GPU 100 %) | 85,15 % | Atteint | [`model_summary.csv`](results/model_summary.csv) | Mesuré |
| Latence p95 | < 50 ms | 0,98 ms | 1,28 ms | 5,68 ms | Atteint | [`benchmark_summary.csv`](results/benchmark_summary.csv) | Mesuré |
| Latence médiane | Pas de cible | 0,56 ms | 0,75 ms | 3,10 ms | — | [`benchmark_summary.csv`](results/benchmark_summary.csv) | Mesuré |
| Débit | ≥ 30 images/s | 1 722 images/s | 1 183 images/s | 274 images/s | Atteint | [`benchmark_summary.csv`](results/benchmark_summary.csv) | Mesuré |
| Taille de l'artefact | < 10 Mo | 2,37 Mo | 2,37 Mo | 42,70 Mo | Atteint | [`model_summary.csv`](results/model_summary.csv) | Mesuré |
| Mémoire pic (RSS processus) | ≤ 2 048 Mio | 1 811 Mio | 2 069 Mio + 5,8 Mio de VRAM | 1 749 Mio + 96 Mio de VRAM | Atteint | [`benchmark_summary.csv`](results/benchmark_summary.csv) | Mesuré |
| Erreurs de service (flux nominal) | ≤ 1 % | 0 % (0 sur 500 requêtes) | Non mesuré | Non mesuré | Atteint | [`monitoring_summary.csv`](results/monitoring_summary.csv) | Mesuré |

La variante GPU dépasse la cible mémoire : le contexte CUDA ajoute environ 260 Mio au processus. `resnet18` dépasse la cible de taille. Le seuil de 10 Mo et les tailles suivent la même convention binaire (1 Mo = 1 024² octets).

## 10. Gates de validation G0 à G6

| Gate | Statut | Preuves |
| --- | --- | --- |
| G0 · Cadrage | PASS | [Cahier des charges](#1-cahier-des-charges-g0) ; notebook section 1 ; cibles initiales datées par le commit `33cc777`, cibles complémentaires datées et signalées comme postérieures aux mesures |
| G1 · Baseline | PASS | [Données et modèles](#3-données-et-modèles-g1) ; [`model_summary.csv`](results/model_summary.csv) ; poids `artifacts/small_cnn_cifar10.pt` ; notebook sections 2 à 4 |
| G2 · Profiling | PASS | [Protocole](#5-protocole-de-mesure-g2) ; [`benchmark_raw.csv`](results/benchmark_raw.csv) ; [`environment.json`](results/environment.json) ; `scripts/benchmark_quick.py` ; goulot : notebook section 8.3 |
| G3 · Optimisation | PASS | [Résultats](#6-résultats-et-comparaison-cpugpu-g2-g3) ; [`comparison_cpu_gpu.csv`](results/comparison_cpu_gpu.csv) ; [`crossover.csv`](results/crossover.csv) ; figures |
| G4 · Déploiement | PASS | [Déploiement](#7-déploiement-g4) ; `src/p01/pipeline.py` ; `app/predict.py` ; `tests/` ; `examples/` |
| G5 · Monitoring | PASS | [Monitoring](#8-monitoring-g5) ; `scripts/monitor.py` ; [`monitoring_log.csv`](results/monitoring_log.csv) ; [`monitoring_summary.csv`](results/monitoring_summary.csv) ; [figure](results/figures/monitoring.png) ; `tests/test_monitoring.py` |
| G6 · Décision | PASS | [Tableau KPI](#9-tableau-kpi-final) ; [instructions testées](#4-installation-et-reproduction) ; [Décision](#11-décision-darchitecture) ; schémas de la [section 2](#2-architecture) ; notebook section 8.6 |

## 11. Décision d'architecture

**Architecture retenue pour le cas temps réel : `small_cnn` sur CPU, une image par requête, en Edge.**

- Elle atteint toutes les cibles, avec une marge d'un facteur 50 sur la latence p95.
- Le GPU n'apporte rien à batch 1 pour ce modèle (speedup de 0,73 dans l'étude et de 1,22 au benchmark réduit, soit moins de 0,2 ms d'écart dans un sens ou dans l'autre) : il ajouterait du coût, de la consommation, environ 260 Mio de mémoire et une dépendance matérielle pour un résultat plus lent.
- L'alternative `resnet18` sur GPU est plus précise (+7,1 points) et tient la latence, mais viole la contrainte de 10 Mo et exige un GPU que le cas temps réel ne justifie pas.

**Quand le GPU devient pertinent :** traitement par lots à partir de 8 images pour `small_cnn` (optimum mesuré au batch 128, environ 93 000 images/s contre 9 000 sur CPU), ou dès qu'un modèle de la taille de ResNet-18 est nécessaire (rentable dès le batch 1, 17 fois le débit du CPU au batch 32).

**Pourquoi.** À batch 1, une image du petit CNN représente trop peu de calcul pour amortir le coût fixe du GPU (lancement des noyaux, synchronisation, transferts). Le batching l'amortirait, mais l'attente qu'il impose est incompatible avec la contrainte de 50 ms pour un flux caméra unique.

**Prochaines améliorations :** fiabiliser les mesures inférieures à la milliseconde (plus de passages, ordre aléatoire, threads limités aux cœurs performants) ; quantifier `resnet18` en INT8 pour tenter de passer sous 10 Mo ; refaire l'étude en 224×224 ; mesurer l'énergie et évaluer le NPU du Core Ultra 9 185H. Conclusion complète : notebook section 8.6.

## 12. Limites

- Les mesures de `small_cnn`, inférieures à la milliseconde, varient fortement entre les deux passages (jusqu'à 108 % d'écart) : le seuil « entre 1 et 8 » est fiable, sa position exacte ne l'est pas.
- Processeur hybride (cœurs performants et économes) : les 16 threads PyTorch ne sont pas équivalents.
- Une seule machine, avec un GPU de portable qui n'est pas représentatif d'une cible Edge ; énergie non mesurée.
- Images 32×32 et prétraitement minimal : le poids des transferts et du prétraitement est sous-estimé par rapport à un cas réel.
- FP32 uniquement ; pas de charge concurrente réelle ni de latence réseau mesurée.
- Les cibles de qualité, débit, mémoire et erreurs ont été fixées après les mesures (section 1).

Liste complète : notebook section 8.7.

## 13. Contributions et usage de l'IA

Projet réalisé seul par Clément Vongsanga : choix du sujet, choix techniques validés, exécution de référence sur sa machine (11/11/2026), relecture et validation des résultats et de l'analyse.

**Aide IA déclarée.** Le code, l'analyse et la rédaction ont été produits avec l'assistance de Claude (Anthropic), sous la direction de l'étudiant. Les commits signés « Claude » dans l'historique Git correspondent à ce travail assisté ; les mesures proviennent exclusivement de l'exécution réelle sur la machine décrite en section 5.

## 14. Références et licences

- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images* — jeu de données CIFAR-10, <https://www.cs.toronto.edu/~kriz/cifar.html>. Les images de `examples/` en sont extraites, à des fins de démonstration.
- He, K., Zhang, X., Ren, S., Sun, J. (2016). *Deep Residual Learning for Image Recognition*, CVPR 2016, <https://arxiv.org/abs/1512.03385>.
- Paszke, A. et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library*, NeurIPS 2019. PyTorch et torchvision sont distribués sous licence BSD-3-Clause.
- Supports du cours Architectures de l'IA (ESEO, 2026-2027) : séances 1 à 7, TD1 (seuils du cahier des charges), TD2 et TD3 ; *Projets_Architecture_IA_2026.pdf* (fiche P01) ; *ArchIA_Guide_Projet_Final_ESEO.pdf*.

# P01 — Vision Edge temps réel : CPU vs GPU

Projet du cours **Architectures de l'IA** (ESEO Paris-Vélizy, 2026-2027).

Objectif : construire un petit système de classification d'images, exécuter le même modèle sur CPU et sur GPU, et déterminer à partir de quelle charge de calcul le GPU devient réellement pertinent — en expliquant pourquoi.

## Architecture étudiée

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

## Contenu du dépôt

| Élément | Rôle |
| --- | --- |
| `P01_cpu_vs_gpu.ipynb` | Notebook unique et autonome : données, modèles, entraînement, outil de mesure, balayage, résultats, analyse |
| `requirements.txt` | Dépendances Python |
| `results/` | Fichiers CSV et figures générés par le notebook (à committer après l'exécution de référence) |
| `data/`, `artifacts/` | Dataset téléchargé et poids entraînés, créés à l'exécution et ignorés par Git |

## Choix techniques

| Sujet | Décision | Raison |
| --- | --- | --- |
| Dataset | CIFAR-10 | Léger, cité par le sujet, assez riche pour un CNN |
| Modèle de base | Petit CNN (environ 0,6 M de paramètres) | Baseline simple et interprétable |
| Variante | ResNet-18 adapté au 32×32 (environ 11 M de paramètres) | Montre que le seuil de rentabilité du GPU dépend de la charge de calcul |
| Framework | PyTorch | Choix explicite du matériel, synchronisation et mémoire GPU mesurables directement |
| Précision numérique | FP32 | Une seule variable change entre les mesures : le matériel |
| Batch sizes | 1, 8, 32, 128, 512, 1024 | Du cas temps réel au traitement par lots |

Cahier des charges de référence (seuils du TD1) : latence p95 inférieure à 50 ms pour une image à la fois, modèle de moins de 10 Mo.

## Protocole de mesure

- Deux périmètres par configuration : **modèle seul** (batch déjà sur le matériel) et **bout en bout** (prétraitement, transfert aller, passe avant, transfert retour).
- Passes d'échauffement non enregistrées, puis 20 à 200 répétitions selon un budget de temps.
- `torch.cuda.synchronize()` avant chaque lecture du chronomètre.
- Mêmes poids, mêmes images et même code pour le CPU et le GPU ; l'accord des prédictions CPU/GPU est vérifié avant le balayage.
- Balayage complet exécuté deux fois pour détecter une dérive des mesures.
- Machine, versions et précision numérique enregistrées dans `results/environment.json`.

Tous les paramètres du protocole sont regroupés dans la classe `ProjectConfig` du notebook.

## Installation

Python 3.10 ou plus récent.

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate
source .venv/bin/activate
```

Installer d'abord PyTorch **avec le support CUDA** en utilisant la commande fournie par le sélecteur officiel, qui dépend du système et de la version de CUDA : <https://pytorch.org/get-started/locally/>. Une installation par simple `pip install torch` peut fournir une version sans GPU.

Installer ensuite le reste :

```bash
pip install -r requirements.txt
```

Vérifier que le GPU est visible :

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Exécution

```bash
jupyter lab P01_cpu_vs_gpu.ipynb
```

Puis « Restart Kernel and Run All Cells ».

Avant l'exécution de référence sur un PC portable : brancher le secteur, activer le mode performance et fermer les autres applications.

- Première exécution : téléchargement de CIFAR-10 et entraînement des deux modèles. Les poids sont ensuite rechargés depuis `artifacts/`.
- Sans GPU, le notebook s'exécute quand même et produit la baseline CPU ; les sections de comparaison sont ignorées.
- Sur Google Colab : importer le notebook, choisir un runtime GPU, exécuter toutes les cellules.

## Fichiers produits dans `results/`

| Fichier | Contenu |
| --- | --- |
| `environment.json` | Machine et versions logicielles |
| `model_summary.csv` | Paramètres, taille, MACs, accuracy de chaque modèle |
| `benchmark_raw.csv` | Une ligne par configuration et par passage du balayage |
| `benchmark_summary.csv` | Moyenne des passages et écart entre passages |
| `comparison_cpu_gpu.csv` | Tableau comparatif CPU/GPU avec le speedup |
| `crossover.csv` | Seuil de rentabilité du GPU par modèle et par périmètre |
| `architecture_cards.csv` | Mini-fiches d'architecture et conformité au cahier des charges |
| `figures/*.png` | Latence, throughput, speedup et décomposition des temps |

## Résultats de référence

Exécution du 11 novembre 2026 sur un PC portable : Intel Core Ultra 9 185H, NVIDIA GeForce RTX 4060 Laptop GPU (8 Go), 31,4 Go de RAM, Windows 11, PyTorch 2.15.0, CUDA 13.2, FP32.

| | `small_cnn` | `resnet18` |
| --- | --- | --- |
| Paramètres | 620 362 | 11 173 962 |
| MACs par image | 10,8 M | 555,4 M |
| Taille FP32 | 2,37 Mo | 42,63 Mo |
| Accuracy de test | 78,05 % | 85,15 % |
| Latence p95 à batch 1, CPU / GPU | 0,98 ms / 1,28 ms | 7,25 ms / 5,68 ms |
| Speedup GPU à batch 1 (bout en bout) | 0,73 | 1,58 |
| Batch size à partir duquel le GPU est plus rapide | 8 | 1 |
| Speedup maximal (bout en bout) | 11,3 au batch 128 | 18,3 au batch 128 |

![Speedup CPU/GPU selon le batch size](results/figures/speedup.png)

Conclusion : pour le cas temps réel (une image à la fois), le petit CNN sur CPU respecte le cahier des charges et le GPU n'apporte rien. Le GPU devient pertinent à partir d'un batch de 8 images pour le petit CNN, et dès la première image pour ResNet-18, qui dépasse en revanche la limite de taille.

Les mesures du petit CNN, inférieures à la milliseconde, varient fortement entre les deux passages du balayage ; l'analyse complète et les limites sont dans la section 8 du notebook.

## État d'avancement

- [x] Cadrage et protocole
- [x] Code : données, modèles, entraînement, outil de mesure, balayage, tableaux et graphiques
- [x] Exécution de référence sur la machine de mesure et ajout de `results/` au dépôt
- [x] Analyse, architecture de déploiement, monitoring et conclusion (section 8 du notebook)
- [ ] Rapport court

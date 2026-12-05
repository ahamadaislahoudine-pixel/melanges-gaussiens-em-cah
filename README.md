# Classification non supervisée : mélanges gaussiens (EM, CEM, SEM) et CAH 🔵🟢🟡

Implémentation **en Python, à partir de zéro**, de méthodes de classification non supervisée sur un jeu de 200 points du plan :
- **algorithme EM** pour les mélanges gaussiens, avec ses variantes **CEM** (classification) et **SEM** (stochastique), pour trois modèles de covariance ;
- **classification ascendante hiérarchique (CAH)** avec l'indice de **Ward** ;
- choix du nombre de classes par le **critère BIC**.

![EM, modèle général](figures/EM_general.png)

## 🛠️ Méthodes

**Mélange gaussien** : Xᵢ | Zᵢ = z ~ N(μ_z, Σ_z), avec des classes Zᵢ cachées. Trois modèles de covariance :

| Modèle | Σ_z | Forme des groupes |
|---|---|---|
| Homoscédastique | σ_z² I | cercles |
| Diagonal | diag(σ²_{z,1}, σ²_{z,2}) | ellipses parallèles aux axes |
| Général | quelconque | ellipses orientées librement |

- **EM** : l'étape E calcule la probabilité de chaque classe pour chaque point (formule de Bayes), l'étape M met à jour les proportions, moyennes et covariances pondérées.
- **CEM** : chaque point est affecté à sa classe la plus probable. Dans le cas homoscédastique à variances égales, c'est l'algorithme des **k-moyennes**.
- **SEM** : la classe de chaque point est tirée au hasard ; l'estimateur final est la moyenne des paramètres au fil des itérations.
- **CAH de Ward** : on fusionne à chaque étape les deux groupes dont la réunion augmente le moins l'inertie intra-classe. Le résultat est identique à celui de `scipy`.

## ✅ Résultats

| Méthode | Log-vraisemblance | Itérations | Accord avec EM général |
|---|---|---|---|
| EM homoscédastique | −527,6 | 31 | 66 % |
| CEM homoscédastique | −539,4 | 7 | 93 % |
| EM diagonal | −493,8 | 38 | 81 % |
| **EM général** | **−455,5** | 11 | — |
| CEM général | −456,3 | 5 | 99,5 % |
| SEM général | −457,1 | 144 | 100 % |
| CAH de Ward | — | — | 55 % |

- Le **modèle général** a de loin la meilleure vraisemblance : les trois groupes sont **allongés et orientés**, et seules des ellipses libres les décrivent bien.
- **CEM** converge en très peu d'itérations ; **SEM** en demande beaucoup plus, mais son aléa l'aide à sortir des mauvais optimums locaux.
- Le **critère BIC** retrouve **K = 3** classes (BIC minimal = 1 001).
- La **CAH de Ward** favorise des groupes ronds. Elle réunit les deux groupes allongés du haut et coupe celui du bas : seulement 55 % d'accord avec le mélange gaussien. Avec d'autres indices, le **lien simple** subit un effet de chaîne (193 points sur 200 dans une même classe).

| Modèle homoscédastique (cercles) | CAH de Ward |
|---|---|
| ![Homoscédastique](figures/EM_homoscedastique.png) | ![Ward](figures/CAH_ward.png) |

| Choix de K par BIC | Autres indices de la CAH |
|---|---|
| ![BIC](figures/choix_K_BIC.png) | ![Indices](figures/CAH_autres_indices.png) |

## ▶️ Reproduire l'analyse

```bash
pip install -r requirements.txt
python exo1.py   # EM, CEM, SEM pour les 3 modèles + choix de K par BIC
python exo2.py   # CAH de Ward et comparaison avec EM
```

## 📁 Structure

```
├── exo1.py        # mélanges gaussiens : EM, CEM, SEM, BIC
├── exo2.py        # classification ascendante hiérarchique (Ward)
├── points.txt     # les 200 points du plan
├── figures/       # toutes les figures générées
└── requirements.txt
```

## 👤 Auteur

**Islahoudine Ahamada** — Master Mathématiques appliquées, Université Côte d'Azur
[LinkedIn](https://www.linkedin.com/in/ahamada-islahoudine-979ab328a/)

*TP de statistique mathématique (M1, Université Côte d'Azur, 2025-2026), réalisé à partir d'un code de départ fourni par l'enseignant.*

# =============================================================================
# TP VI - Statistique mathématique - Exercice 2
# Classification ascendante hiérarchique (CAH) avec l'indice de Ward
# =============================================================================
#
# PRINCIPE DE LA CAH
# ------------------
# On part de n classes contenant chacune un seul point. À chaque étape, on
# FUSIONNE les deux classes les plus "proches" au sens d'un indice de
# dissimilarité, jusqu'à n'avoir plus qu'une classe. On obtient une hiérarchie
# de partitions (le dendrogramme) dans laquelle on lit la partition en K classes.
#
# INDICE DE WARD
# --------------
#     d_W(A, B) = |A| |B| / (|A| + |B|) * ||mu_A - mu_B||^2
# où mu_A est le barycentre de A. C'est exactement l'AUGMENTATION de l'inertie
# intra-classe quand on fusionne A et B : Ward fusionne donc à chaque étape les
# deux classes dont la fusion "abîme" le moins l'homogénéité des groupes.
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy
from scipy.stats import multivariate_normal
from pathlib import Path

# Dossier où l'on enregistre les figures (pour le README GitHub)
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

X = np.loadtxt('points.txt')

plt.figure(figsize=(5, 5))
plt.scatter(X[:,0], X[:,1], s=10)
plt.title("Visualisation des points")
plt.show()

#%%

def CAH(X, K):
    ''' Effectue une classification ascendente hiérarchique de X.
    X : points à classifier
    K : taille de la partition à renvoyer (< n)
    Renvoie :
      fusion : tableau (n-1) x 3, ligne = [i, j, dissimilarité de la fusion]
               (ajout de la 3e colonne pour tracer les hauteurs de fusion)
      partition_to_return : la partition en K classes (liste de listes d'indices)
    '''
    X = np.copy(X) # Copie pour éviter la modification en place de X
    n = X.shape[0]
    fusion = np.zeros((n-1,3))
    partition = [[i] for i in range(n)]
    partition_to_return = []

    # Pour aller plus vite, on garde en mémoire la taille et le barycentre de
    # chaque classe (au lieu de les recalculer à chaque comparaison)
    tailles = [1 for i in range(n)]
    centres = [X[i,:] for i in range(n)]

    for ind in range(n-1):
        if (ind % 50 == 0):
            print(f"Reste {n-ind} ensembles")
        # Quand il reste exactement K classes, on mémorise la partition
        if (ind == n-K):
            partition_to_return = deepcopy(partition)

        # Trouve la paire à fusionner : celle de plus petite dissimilarité
        best_diss = np.inf
        best_pair = [0,0]
        for i in range(1,n-ind):
            for j in range(i):
                cur_diss = dWard(tailles[i], centres[i], tailles[j], centres[j])
                if (cur_diss < best_diss):
                    best_diss = cur_diss
                    best_pair = [i,j]

        # Fusionne
        i,j = best_pair
        fusion[ind,:] = [i,j,best_diss]

        # Le barycentre de la réunion est la moyenne des barycentres pondérée
        # par les tailles ; la classe fusionnée prend la place i, on retire j
        centres[i] = (tailles[i]*centres[i] + tailles[j]*centres[j]) / (tailles[i] + tailles[j])
        tailles[i] = tailles[i] + tailles[j]
        centres.pop(j)
        tailles.pop(j)

        # Met à jour la partition
        partition[i] = partition[i] + partition[j]
        partition.pop(j)
    return fusion, partition_to_return


def dWard(taille_A, centre_A, taille_B, centre_B):
    ''' Indice de Ward entre deux classes A et B, à partir de leurs tailles
    |A|, |B| et de leurs barycentres mu_A, mu_B. '''
    return taille_A * taille_B / (taille_A + taille_B) * np.sum((centre_A - centre_B)**2)


#%%

K=3
fusion, partition = CAH(X, K)

#%%

plt.figure(figsize=(5, 5))
base_colors = plt.cm.rainbow(np.arange(K)/K)[:, :3]
for z in range(K):
    plt.scatter(X[partition[z],0], X[partition[z],1], s=10,
                color=base_colors[z,:])
plt.title("Visualisation de la classification (CAH, Ward)")
plt.tight_layout()
plt.savefig(FIG / "CAH_ward.png", dpi=110)
plt.show()

#%%
# (ajout) Hauteurs des dernières fusions : un grand saut indique qu'on fusionne
# des groupes très différents. On coupe juste avant ce saut pour choisir K.
plt.figure(figsize=(6, 4))
nb = 10
plt.bar(np.arange(nb + 1, 1, -1), fusion[-nb:, 2])   # la dernière fusion part de 2 classes
plt.xlabel("Nombre de classes AVANT la fusion")
plt.ylabel("Indice de Ward de la fusion")
plt.title("Hauteur des 10 dernières fusions")
plt.xticks(range(2, nb + 2))
plt.tight_layout()
plt.savefig(FIG / "CAH_hauteurs_fusion.png", dpi=110)
plt.show()
# Lecture : la fusion de 2 classes en 1 coûte de loin le plus cher, puis il y a
# un second saut entre 4 et 3 classes. La hiérarchie de Ward suggère donc
# plutôt 2 (ou 4) classes que 3 : ce n'est pas la structure en 3 groupes
# allongés que trouve le mélange gaussien général.

#%%
# -----------------------------------------------------------------------------
# QUESTION 2 - Comparaison avec l'exercice 1
# -----------------------------------------------------------------------------
# On compare à la classification du mélange gaussien général (EM), enregistrée
# par exo1.py dans classes_EM_general.txt.
from itertools import permutations

classe_CAH = np.zeros(X.shape[0], dtype=int)
for z in range(K):
    classe_CAH[partition[z]] = z

def accord(classe_a, classe_b, K=3):
    """Proportion de points dans la même classe, au meilleur renommage près."""
    return max(np.mean(np.array(perm)[classe_a] == classe_b)
               for perm in permutations(range(K)))

try:
    classe_EM = np.loadtxt("classes_EM_general.txt", dtype=int)
    print(f"Accord CAH (Ward) / EM général : {100*accord(classe_CAH, classe_EM):.1f} %")
except OSError:
    print("Lancer d'abord exo1.py pour comparer avec EM.")

# Commentaire (accord d'environ 55 % seulement) :
# - Ward cherche des classes de faible inertie, donc plutôt "rondes" : il se
#   comporte comme les k-moyennes / CEM homoscédastique. Ici il réunit les deux
#   groupes allongés du haut à droite et coupe en deux le groupe du bas.
# - Le mélange gaussien général autorise des ellipses allongées et orientées :
#   il s'adapte mieux à la forme réelle des groupes de ce jeu de données.
# - La CAH ne dépend d'aucune initialisation (résultat déterministe) et donne
#   toute la hiérarchie, mais elle coûte au moins n^2 calculs par étape.

#%%
# -----------------------------------------------------------------------------
# QUESTION 4 (bonus) - Autres indices de dissimilarité
# -----------------------------------------------------------------------------
# On utilise scipy (plus rapide) : on vérifie d'abord qu'il retrouve notre
# CAH de Ward, puis on teste le lien simple (distance minimale entre deux
# points des classes), le lien complet (distance maximale) et le lien moyen.
from scipy.cluster.hierarchy import linkage, fcluster

fig, ax = plt.subplots(1, 4, figsize=(18, 4.5))
for k, methode in enumerate(["ward", "single", "complete", "average"]):
    Z = linkage(X, method=methode)
    classe = fcluster(Z, t=K, criterion="maxclust") - 1
    ax[k].scatter(X[:,0], X[:,1], s=10, c=base_colors[classe])
    ax[k].set_title(f"Lien '{methode}' : effectifs {np.bincount(classe)}")
    print(f"{methode:>9s} : effectifs {np.bincount(classe)}, "
          f"accord avec notre CAH de Ward = {100*accord(classe, classe_CAH):.1f} %")
plt.tight_layout()
plt.savefig(FIG / "CAH_autres_indices.png", dpi=110)
plt.show()
# Le lien simple produit un "effet de chaîne" : il isole quelques points
# éloignés et met presque tout le reste dans une seule classe (193 points sur 200).
# Le lien moyen a le même défaut, en moins fort. Les liens de Ward et complet
# donnent des groupes compacts et très proches l'un de l'autre.

# =============================================================================
# TP VI - Statistique mathématique - Exercice 1
# Classification par modèle de mélange gaussien : algorithmes EM, CEM et SEM
# =============================================================================
#
# MODÈLE
# ------
# On observe X_1, ..., X_n dans R^2 et on suppose qu'il existe des classes
# cachées Z_i dans {1, ..., K} (ici K = 3) telles que
#     P(Z_i = z) = pi_z        et        X_i | Z_i = z  ~  N(mu_z, Sigma_z).
# Les paramètres à estimer sont theta = (pi_z, mu_z, Sigma_z) pour z = 1..K.
#
# ALGORITHME EM (formules générales)
# ----------------------------------
# Étape E : probabilité que X_i vienne de la classe z, avec les paramètres actuels
#     p[z,i] = pi_z N(X_i ; mu_z, Sigma_z) / sum_z' pi_z' N(X_i ; mu_z', Sigma_z')
# Étape M : on maximise sum_i sum_z p[z,i] log( pi_z N(X_i ; mu_z, Sigma_z) ),
# ce qui donne, en notant n_z = sum_i p[z,i] (effectif "moyen" de la classe z) :
#     pi_z = n_z / n
#     mu_z = (1 / n_z) sum_i p[z,i] X_i                (moyenne pondérée)
#     Sigma_z : dépend de la contrainte choisie (voir les fonctions update_Sigma_*)
#
#   1. Homoscédastique, Sigma_z = sigma_z^2 I_2 (cercles) :
#          sigma_z^2 = (1 / (2 n_z)) sum_i p[z,i] ||X_i - mu_z||^2
#   2. Diagonale, Sigma_z = diag(sigma_{z,1}^2, sigma_{z,2}^2) :
#          sigma_{z,j}^2 = (1 / n_z) sum_i p[z,i] (X_{i,j} - mu_{z,j})^2
#      Visuellement : les ellipses ont leurs axes PARALLÈLES aux axes du repère.
#   3. Général, Sigma_z quelconque (ellipses orientées librement) :
#          Sigma_z = (1 / n_z) sum_i p[z,i] (X_i - mu_z)(X_i - mu_z)^T
#
# ALGORITHME CEM (Classification EM)
# ----------------------------------
# Même chose, mais après l'étape E on remplace p[z,i] par 1 pour la classe la
# plus probable et 0 pour les autres : chaque point est affecté à UNE classe,
# et l'étape M calcule les moyennes / variances de chaque groupe.
# Lien avec les k-moyennes : dans le cas homoscédastique avec des sigma_z et
# des pi_z tous égaux, la classe la plus probable est celle dont le centre mu_z
# est le plus proche de X_i, et mu_z devient la moyenne du groupe : c'est
# EXACTEMENT l'algorithme des k-moyennes. CEM en est une généralisation.
#
# ALGORITHME SEM (Stochastic EM)
# ------------------------------
# Après l'étape E, on TIRE au hasard une classe Z'_i selon les probabilités
# p[., i], puis on remplace p[z,i] par 1{Z'_i = z}.
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import multivariate_normal
from pathlib import Path

# Graine aléatoire (pour que SEM et les initialisations aléatoires soient reproductibles)
np.random.seed(0)

# Dossier où l'on enregistre les figures (pour le README GitHub)
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# Chargement des données : 200 points de R^2, une ligne par point
X = np.loadtxt('points.txt')

plt.figure(figsize=(5, 5))
plt.scatter(X[:,0], X[:,1], s=10)
plt.title("Visualisation des points")
plt.savefig(FIG / "ex1_points.png", dpi=110)
plt.show()

#%%
# EM

def EM(pi, mu, Sigma, X, update_Sigma, tol=1e-2, variant="EM", animate=True, nom_figure=None):
    ''' Estime les paramètres d'un mélange gaussien via l'algorithme EM.
    pi, mu, Sigma : paramètres initiaux
    X : les points du jeu de données
    update_Sigma : fonction qui prend X et un vecteur de poids et renvoit
        la nouvelle valeur des matrices de covariance
    tol : arrêter l'algorithme quand le paramètre bouge de moins que ça
    variant : "EM" (default), "CEM" or "SEM"
    animate : True pour tracer les estimateurs à chaque étape de l'algo
    nom_figure : (ajout) nom du fichier PNG où enregistrer la figure finale
    '''
    # Copie pour éviter les modifications en place des entrées
    pi = np.copy(pi)
    mu = np.copy(mu)
    Sigma = np.copy(Sigma)

    K = mu.shape[0]
    n = X.shape[0]
    p = np.zeros((K,n))
    logV = []
    iteration = 0
    crit_prev = -np.inf
    crit = 0

    # (ajout) Pour SEM : somme des paramètres obtenus à chaque itération,
    # afin de renvoyer à la fin leur MOYENNE (estimateur final conseillé)
    somme_pi, somme_mu, somme_Sigma = 0, 0, 0

    while(True):
        # Etape E : calculer p[z,i] = p_{mu,Sigma}(Z_i = z | X_i = X[i,:])
        # On calcule d'abord pi_z * densité de N(mu_z, Sigma_z) en chaque point...
        for z in range(K):
            p[z,:] = pi[z] * multivariate_normal.pdf(X, mean=mu[z,:], cov=Sigma[z,:])
        # ... la somme sur z donne la densité du mélange en chaque point X_i
        densite_melange = p.sum(axis=0)
        # ... puis on normalise (formule de Bayes) : chaque colonne somme à 1
        p = p / densite_melange

        # Calcul de la log-vraisemblance : sum_i log( sum_z pi_z N(X_i; mu_z, Sigma_z) )
        curLogV = np.sum(np.log(densite_melange))
        logV.append(curLogV)

        if (variant == "CEM"):
            # Classification "dure" : 1 pour la classe la plus probable, 0 sinon
            classe = np.argmax(p, axis=0)
            p = np.zeros((K,n))
            p[classe, np.arange(n)] = 1
            crit = curLogV
        elif (variant == "SEM"):
            # Classification "tirée au hasard" selon les probabilités p[:,i]
            u = np.random.rand(n)
            classe = np.argmax(np.cumsum(p, axis=0) > u, axis=0)   # tirage de Z'_i
            p = np.zeros((K,n))
            p[classe, np.arange(n)] = 1
            # Critère d'arrêt : moyenne des log-vraisemblances depuis le début
            crit = (iteration*crit + curLogV) / (iteration+1)
        else:
            crit = curLogV
        iteration = iteration+1

        # Critère d'arrêt : le critère n'augmente presque plus
        if (crit - crit_prev < tol):
            break
        crit_prev = crit

        if animate:
            # Tracé des estimateurs actuels
            base_colors = plt.cm.rainbow(np.arange(K)/K)[:, :3]
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.scatter(X[:,0], X[:,1], s=10, c=p.T @ base_colors)
            ax.scatter(mu[:,0], mu[:,1], s=50, marker='x', c="red")
            ax.set_title(f"Etape {iteration}")
            for z in range(K):
                ell = get_ellipse(mu[z,:], Sigma[z,:],
                                  edgecolor=base_colors[z,:])
                ax.add_patch(ell)
            plt.show()

        # Etape M : mise à jour des paramètres pi, mu, Sigma
        n_z = p.sum(axis=1)                    # effectif (pondéré) de chaque classe
        pi = n_z / n                           # proportions
        mu = (p @ X) / n_z[:, None]            # moyennes pondérées
        for z in range(K):
            # La covariance de la classe z se calcule sur les points centrés
            # en mu_z, pondérés par p[z,:]
            Sigma[z] = update_Sigma(X - mu[z,:], p[z,:])

        if variant == "SEM":
            somme_pi = somme_pi + pi
            somme_mu = somme_mu + mu
            somme_Sigma = somme_Sigma + Sigma

    # (ajout) Pour SEM, l'estimateur final est la moyenne des paramètres obtenus
    if variant == "SEM" and iteration > 1:
        nb = iteration - 1
        pi, mu, Sigma = somme_pi / nb, somme_mu / nb, somme_Sigma / nb
        for z in range(K):
            p[z,:] = pi[z] * multivariate_normal.pdf(X, mean=mu[z,:], cov=Sigma[z,:])
        p = p / p.sum(axis=0)

    # Tracé des estimateurs finaux
    base_colors = plt.cm.rainbow(np.arange(K)/K)[:, :3]
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].scatter(X[:,0], X[:,1], s=10, c=p.T @ base_colors)
    ax[0].scatter(mu[:,0], mu[:,1], s=50, marker='x', c="red")
    ax[0].set_title("Après classification")
    for z in range(K):
        ell = get_ellipse(mu[z,:], Sigma[z,:],
                          edgecolor=base_colors[z,:])
        ax[0].add_patch(ell)

    # Tracé de la log-vraisemblance au cours de l'EM
    ax[1].plot(logV)
    ax[1].set_title("Evolution de la log-vraisemblance")
    ax[1].set_xlabel("Itération")
    if nom_figure is not None:
        fig.suptitle(nom_figure.replace("_", " ").replace(".png", ""))
        plt.savefig(FIG / nom_figure, dpi=110)
    plt.show()

    print(f"Fini en {iteration} itérations, log-vrais = {logV[-1]:.2e}")
    return pi, mu, Sigma, p, logV


def get_ellipse(mean, cov, radius=1, **kwargs):
    ''' Ellipse de niveau de la loi N(mean, cov) (à "radius" écarts-types). '''
    # Diagonalisation
    vals, vecs = np.linalg.eigh(cov)
    # Angle de rotation
    angle = np.degrees(np.arctan2(vecs[1,0], vecs[0,0]))
    # Longueur des axes
    width, height = 2*radius*np.sqrt(vals)

    ell = Ellipse(xy=mean,
                  width=width,
                  height=height,
                  angle=angle,
                  facecolor='none',
                  linewidth=2,
                  **kwargs)
    return ell


#%%
# Mise à jour de la covariance d'UNE classe.
# X : points déjà centrés (X_i - mu_z), weights : vecteur des p[z,i]

def update_Sigma_homoscedastique(X, weights):
    # sigma^2 = moyenne pondérée de ||X_i - mu_z||^2, divisée par la dimension (2)
    sigma2 = np.sum(weights * np.sum(X**2, axis=1)) / (X.shape[1] * weights.sum())
    return sigma2 * np.eye(X.shape[1])

def update_Sigma_heteroscedastique(X, weights):
    # Une variance par coordonnée, covariance nulle : matrice diagonale
    variances = (weights @ X**2) / weights.sum()
    return np.diag(variances)

def update_Sigma_general(X, weights):
    # Matrice de covariance pondérée complète : sum_i w_i x_i x_i^T / sum_i w_i
    return (X.T * weights) @ X / weights.sum()

#%%
# Initialisation fixe proposée : 3 centres, proportions égales, covariances identité
pi_0 = np.array([1/3,1/3,1/3])
mu_0 = np.array([[0.,-1], [1,3], [2,2]])
Sigma_0 = np.array([np.diag(np.ones(2)),
                    np.diag(np.ones(2)),
                    np.diag(np.ones(2))])

# Ou alors, pour une initialisation où
# - mu contient des points différents de l'échantillon tirés au hasard
# - pi est une uniforme
# - les variances sont l'identité
def random_init(X, K):
    pi_0 = np.ones(K)/K
    n = X.shape[0]
    chosenPoints = np.random.choice(np.arange(n), K, replace=False)
    mu_0 = X[chosenPoints,:]
    Sigma_0 = np.tile(np.diag(np.ones(2)), (K, 1, 1))
    return pi_0, mu_0, Sigma_0
#pi_0, mu_0, Sigma_0 = random_init(X,3)

plt.figure(figsize=(5, 5))
plt.scatter(X[:,0], X[:,1], s=10)
plt.scatter(mu_0[:,0], mu_0[:,1], s=50, marker='x', c="red")
plt.title("Points initiaux")
plt.show()

# (ajout) On garde tous les résultats pour les comparer à la fin
resultats = {}

#%%
# 1. Homoscédastique (cercles)
# animate=True : on voit les ellipses évoluer étape par étape
res = EM(pi_0, mu_0, Sigma_0, X, update_Sigma_homoscedastique,
         nom_figure="EM_homoscedastique.png")
resultats["EM homoscédastique"] = res
#%%
res = EM(pi_0, mu_0, Sigma_0, X, update_Sigma_homoscedastique, variant="CEM",
         animate=False, nom_figure="CEM_homoscedastique.png")
resultats["CEM homoscédastique"] = res
#%%
res = EM(pi_0, mu_0, Sigma_0, X, update_Sigma_homoscedastique, variant="SEM",
         animate=False, nom_figure="SEM_homoscedastique.png")
resultats["SEM homoscédastique"] = res

#%%
# 2. Variance diagonale (ellipses parallèles aux axes)

res = EM(pi_0, mu_0, Sigma_0, X, update_Sigma_heteroscedastique,
         animate=False, nom_figure="EM_diagonal.png")
resultats["EM diagonal"] = res
#%%
res = EM(pi_0, mu_0, Sigma_0, X, update_Sigma_heteroscedastique,variant="CEM",
         animate=False, nom_figure="CEM_diagonal.png")
resultats["CEM diagonal"] = res
#%%
res = EM(pi_0, mu_0, Sigma_0, X, update_Sigma_heteroscedastique,variant="SEM",
         animate=False, nom_figure="SEM_diagonal.png")
resultats["SEM diagonal"] = res

#%%
# 3. Général (ellipses orientées librement)

res = EM(pi_0, mu_0, Sigma_0, X, update_Sigma_general,
         animate=False, nom_figure="EM_general.png")
resultats["EM général"] = res
#%%
res = EM(pi_0, mu_0, Sigma_0, X, update_Sigma_general, variant="CEM",
         animate=False, nom_figure="CEM_general.png")
resultats["CEM général"] = res
#%%
res = EM(pi_0, mu_0, Sigma_0, X, update_Sigma_general, variant="SEM",
         animate=False, nom_figure="SEM_general.png")
resultats["SEM général"] = res

#%%
# -----------------------------------------------------------------------------
# (ajout) Tableau récapitulatif
# -----------------------------------------------------------------------------
# Pour chaque méthode : log-vraisemblance finale, nombre d'itérations, effectif
# des classes, et accord avec la classification de "EM général" (proportion de
# points classés pareil, après avoir fait correspondre les numéros de classes).
from itertools import permutations

def accord(classe_a, classe_b, K=3):
    """Proportion de points dans la même classe, au meilleur renommage près."""
    return max(np.mean(np.array(perm)[classe_a] == classe_b)
               for perm in permutations(range(K)))

reference = np.argmax(resultats["EM général"][3], axis=0)
print(f"\n{'Méthode':<24}{'log-vrais.':>12}{'itér.':>7}   effectifs      accord avec EM général")
for nom, (pi, mu, Sigma, p, logV) in resultats.items():
    classe = np.argmax(p, axis=0)
    effectifs = np.bincount(classe, minlength=3)
    print(f"{nom:<24}{logV[-1]:>12.1f}{len(logV):>7}   {str(effectifs):<15}{100*accord(classe, reference):.1f} %")

# Classes finales de EM général (sauvegardées pour les comparer à la CAH, exo2.py)
np.savetxt("classes_EM_general.txt", reference, fmt="%d")

#%%
# -----------------------------------------------------------------------------
# QUESTION 4 (bonus) - Réponses sur CEM et SEM
# -----------------------------------------------------------------------------
# (a) CEM converge en un nombre FINI d'itérations : il y a un nombre fini de
#     partitions et le critère de vraisemblance classifiante augmente à chaque
#     étape, donc la partition finit par ne plus changer (comme les k-moyennes).
#     SEM ne converge pas au sens strict : à cause du tirage aléatoire, les
#     paramètres fluctuent autour d'une valeur stable (chaîne de Markov qui
#     atteint un régime stationnaire). D'où l'utilisation de la moyenne des
#     paramètres au fil des itérations.
# (b) Non. EM fait toujours croître la vraisemblance observée. CEM fait croître
#     la vraisemblance "classifiante" (celle où les Z_i sont fixés), pas la
#     vraisemblance observée ; SEM peut la faire baisser d'une itération à
#     l'autre (on le voit sur les courbes : elle oscille).
# (c) CEM est plus rapide (peu d'itérations) et donne directement une partition.
#     SEM, grâce à son aléa, peut sortir d'un mauvais maximum local où EM resterait
#     bloqué, et dépend moins de l'initialisation.

#%%
# -----------------------------------------------------------------------------
# QUESTION 5 (bonus) - Choix du nombre de classes K par le critère BIC
# -----------------------------------------------------------------------------
# BIC = -2 log-vraisemblance + (nombre de paramètres) x log(n).
# Pour le modèle général en dimension 2 avec K classes :
#   (K - 1) proportions + 2K moyennes + 3K covariances (matrice symétrique 2x2).
# On garde le K qui minimise le BIC. Pour chaque K, on lance EM depuis
# 10 initialisations aléatoires et on garde la meilleure vraisemblance.
n = X.shape[0]
K_grille = range(1, 7)
BIC = []
for K in K_grille:
    meilleure = -np.inf
    for essai in range(10):
        pi_i, mu_i, Sigma_i = random_init(X, K)
        try:
            logV = EM(pi_i, mu_i, Sigma_i, X, update_Sigma_general,
                      tol=1e-4, animate=False)[4]
            meilleure = max(meilleure, logV[-1])
        except (np.linalg.LinAlgError, ValueError):
            pass       # initialisation dégénérée (classe vide) : on l'ignore
        plt.close("all")
    nb_param = (K - 1) + 2*K + 3*K
    BIC.append(-2*meilleure + nb_param*np.log(n))

K_bic = list(K_grille)[int(np.argmin(BIC))]
print(f"\nBIC pour K = 1..6 : {np.round(BIC, 1)}")
print(f"K choisi par le BIC : {K_bic}")

plt.figure(figsize=(6, 4))
plt.plot(list(K_grille), BIC, marker="o")
plt.axvline(K_bic, color="red", linestyle="--", label=f"K choisi = {K_bic}")
plt.xlabel("Nombre de classes K")
plt.ylabel("BIC")
plt.title("Choix de K par le critère BIC (modèle général)")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "choix_K_BIC.png", dpi=110)
plt.show()

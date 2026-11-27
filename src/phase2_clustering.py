"""Phase II : k-means, indice de Davies-Bouldin, caractérisation des clusters.

Paramètres = ceux de RapidMiner (config.yaml) : k = 8, 10 initialisations,
100 itérations, distance euclidienne, pas de normalisation, graine 5000.
Caractérisation (Section 5 de l'article) : écart relatif du centroïde à la
moyenne globale, en %, puis les 3 catégories de plus grand |écart|.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score

from src.config import CFG

CATS = [f"c{i}" for i in range(1, 10)]
CAT_NAMES = ["Safety and legal issues", "Harassment and abuse",
             "Health, well-being, and public concerns", "Social and political discourse",
             "Personal experiences and impacts", "Diversity and rights advocacy",
             "Misinformation and communication", "Ethical and business conduct",
             "Expressions and public engagement"]

# Profils publiés (Section 5) : 3 catégories par cluster, écart à la moyenne en %.
# Problematic / misinformation : l'article écrit « 157,34 % below average » pour
# un niveau « very high » ; c'est une coquille (vérifié sur S3) -> +157,34.
ARTICLE_PROFILES = {
    0: ("Contentious", {"c6": 229.77, "c2": 151.12, "c4": 131.44}),
    1: ("Bland",       {"c6": -96.22, "c1": -83.92, "c5": -77.21}),
    2: ("Benign",      {"c2": -82.06, "c7": -77.31, "c1": -75.63}),
    3: ("Problematic", {"c8": 237.81, "c7": 157.34, "c6": -67.58}),
    4: ("Abusive",     {"c2": 159.62, "c8": -64.60, "c1": 60.21}),
    5: ("Neutral",     {"c1": -89.34, "c6": -88.77, "c2": -82.36}),
    6: ("Engaging",    {"c4": 128.08, "c6": 74.94, "c1": -62.89}),
    7: ("Risk-laden",  {"c1": 121.34, "c2": -75.09, "c3": 57.57}),
}


def _km(k, X):
    p = CFG["kmeans"]
    return KMeans(n_clusters=k, n_init=p["n_init"], max_iter=p["max_iter"],
                  random_state=p["random_state"]).fit(X)


def db_curve(X, k_range=None) -> pd.DataFrame:
    """Indice de Davies-Bouldin pour chaque k (plus bas = mieux)."""
    lo, hi = k_range or CFG["kmeans"]["k_range"]
    rows = [{"k": k, "davies_bouldin": davies_bouldin_score(X, _km(k, X).labels_)}
            for k in range(lo, hi + 1)]
    return pd.DataFrame(rows)


def fit_kmeans(X, k=None):
    return _km(k or CFG["kmeans"]["k"], X)


def relative_profiles(X, labels) -> pd.DataFrame:
    """Écart relatif (%) du centroïde de chaque cluster à la moyenne globale."""
    X = np.asarray(X, float)
    mu = X.mean(0)
    rows = {k: (X[labels == k].mean(0) - mu) / mu * 100 for k in np.unique(labels)}
    return pd.DataFrame(rows, index=CATS).T


def level_word(r: float) -> str:
    """Seuils choisis pour traduire un écart en niveau (l'article ne les donne pas)."""
    a = abs(r)
    if r > 0:
        return "Extremely high" if a > 200 else "Very high" if a > 100 else "High"
    return "Low"


def top3(profiles: pd.DataFrame) -> pd.DataFrame:
    """Les 3 catégories de plus grand |écart| par cluster (= critères TODIM)."""
    rows = []
    for k, r in profiles.iterrows():
        for rank, c in enumerate(r.abs().sort_values(ascending=False).index[:3], 1):
            rows.append({"cluster": k, "rang": rank, "catégorie": CAT_NAMES[CATS.index(c)],
                         "écart %": round(r[c], 2), "niveau": level_word(r[c])})
    return pd.DataFrame(rows)


def match_to_article(profiles: pd.DataFrame) -> dict:
    """Associe chaque cluster trouvé à un cluster de l'article (algorithme hongrois).
    Coût = somme des |écart nous - écart article| sur les 3 catégories publiées."""
    ours = list(profiles.index)
    cost = np.array([[sum(abs(profiles.loc[k, c] - v) for c, v in ARTICLE_PROFILES[a][1].items())
                      for a in range(8)] for k in ours])
    r, c = linear_sum_assignment(cost)
    return {int(ours[i]): int(c[j]) for j, i in enumerate(r)}


def compare_with_article(profiles: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    rows = []
    for k, a in sorted(mapping.items(), key=lambda t: t[1]):
        name, prof = ARTICLE_PROFILES[a]
        for c, v in prof.items():
            rows.append({"cluster article": f"{a} {name}", "notre cluster": k,
                         "catégorie": CAT_NAMES[CATS.index(c)], "article %": v,
                         "nous %": round(profiles.loc[k, c], 2),
                         "écart (points)": round(profiles.loc[k, c] - v, 2)})
    return pd.DataFrame(rows)


def ari(labels_a, labels_b) -> float:
    return adjusted_rand_score(labels_a, labels_b)

"""Phase III : méthode TODIM codée à la main (équations 4 à 8 de l'article).

Corrections par rapport au texte de l'article (vérifiées sur calculation_mcdm.xlsx) :
- éq. (5) cas du milieu : 0 si x_ij = x_i'j (et non « si x_ij = 0 ») ;
- éq. (6)-(7) : la dominance globale somme sur les critères ET sur toutes les
  alternatives i' : delta(A_i) = sum_i' sum_j phi_j(A_i, A_i') ;
- le Tableau 5 de l'article contient déjà les valeurs normalisées xi (pas delta).
Le fichier Excel des auteurs utilise theta = 1 et le classement RANK d'Excel
(ex aequo au même rang, puis on saute des places = rankdata(method="min")).
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ALTERNATIVES = ["Content Removal", "Content Demotion", "Account Suspension",
                "Permanent Bans", "Warning Labels", "Age Restrictions",
                "Shadow Banning", "Appeals Process"]


def todim(X, w, theta: float = 1.0):
    """X : matrice (m alternatives x n critères), à maximiser.
    w : poids des critères (somme 1).  theta : atténuation des pertes.
    Renvoie (delta, xi, rang) ; rang 1 = meilleure alternative."""
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    wr = w / w.max()                          # éq. (4) : critère de référence = poids max
    S = wr.sum()
    m = X.shape[0]
    delta = np.zeros(m)
    for i in range(m):
        for k in range(m):
            diff = X[i] - X[k]
            gain, loss = diff > 0, diff < 0
            delta[i] += np.sqrt(wr[gain] * diff[gain] / S).sum()                 # éq. (5), gain
            delta[i] -= (np.sqrt(S * (-diff[loss]) / wr[loss]) / theta).sum()     # éq. (5), perte
    span = delta.max() - delta.min()
    xi = (delta - delta.min()) / span if span > 0 else np.ones(m)                 # éq. (7)
    rank = rankdata(-np.round(xi, 10), method="min").astype(int)                  # éq. (8)
    return delta, xi, rank


def load_cluster_inputs(path):
    """Lit calculation_mcdm.xlsx -> {cluster: (X 8x3, poids, theta, xi_excel)}."""
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True)
    desc = wb["Cluster Description"]
    out = {}
    for c in range(8):
        ws = wb[f"Cluster {c}"]
        X = np.array([[ws.cell(r, col).value for col in (3, 4, 5)] for r in range(4, 12)], float)
        w = np.array([desc.cell(3 + c, col).value for col in (8, 9, 10)], float)
        xi_excel = np.array([ws.cell(r, 20).value for r in range(4, 12)], float)
        out[c] = (X, w, float(ws["L2"].value), xi_excel)
    return out


def rank_table(inputs, theta=None) -> pd.DataFrame:
    """Tableau 6 de l'article : rang de chaque décision dans chaque cluster."""
    cols = {}
    for c, (X, w, th, _) in inputs.items():
        cols[f"Cluster {c}"] = todim(X, w, th if theta is None else theta)[2]
    return pd.DataFrame(cols, index=ALTERNATIVES)


# ---------------- Analyses ajoutées (robustesse) ----------------

def incomparable_pairs(X):
    """Paires (a, b) où chacune gagne sur au moins un critère (vrai arbitrage).
    Sans telles paires, l'ordre est fixé par dominance : toute méthode raisonnable
    et tout jeu de poids donnent le même classement."""
    X = np.asarray(X, float)
    m = len(X)
    return [(a, b) for a in range(m) for b in range(a + 1, m)
            if (X[a] > X[b]).any() and (X[a] < X[b]).any()]


def weight_sensitivity(X, w, theta=1.0, n=2000, concentration=None, seed=0):
    """Tire n jeux de poids (loi de Dirichlet) et mesure la stabilité du classement.
    concentration=None -> Dirichlet(1,1,1) (poids uniformes au hasard) ;
    sinon Dirichlet(concentration * w) (poids proches de ceux de l'article).
    Renvoie (part de classements identiques, fréquence de 1re place par alternative)."""
    rng = np.random.default_rng(seed)
    base = todim(X, w, theta)[2]
    alpha = np.ones(len(w)) if concentration is None else concentration * np.asarray(w, float)
    same, first = 0, np.zeros(len(X))
    for _ in range(n):
        r = todim(X, rng.dirichlet(alpha), theta)[2]
        same += np.array_equal(r, base)
        first[r == 1] += 1
    return same / n, first / n


def theta_sensitivity(X, w, thetas=(0.25, 0.5, 1, 2, 4)) -> pd.DataFrame:
    return pd.DataFrame({f"theta={t}": todim(X, w, t)[2] for t in thetas}, index=ALTERNATIVES)

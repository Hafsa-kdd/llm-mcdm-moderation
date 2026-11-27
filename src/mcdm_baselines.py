"""Méthodes de comparaison (Tableau 7 de l'article) : TOPSIS, PROMETHEE II, ELECTRE.

Les fonctions *_excel reproduisent EXACTEMENT les calculs de calculation_mcdm.xlsx
(vérifié par tests/test_mcdm_baselines.py) :
- topsis_excel    : matrice pondérée par les poids relatifs w/max(w), SANS
                    normalisation vectorielle ; idéal = max, anti-idéal = min.
- promethee_excel : préférence linéaire P = max(0, écart) (q = 0, p = 1),
                    flux nets phi = (phi+ - phi-), sommes divisées par m - 1.
- electre_excel   : crédibilité = concordance x (1 - discordance), puis
                    score = somme ligne - somme colonne. Ce n'est PAS un ELECTRE II
                    complet : pas de seuils c+/c0/c-, pas de surclassement fort/faible.
electre_ii() est une vraie version ELECTRE II (seuils + distillations), pour comparer.
Tous les critères sont à maximiser. Rang 1 = meilleure alternative (RANK d'Excel).
"""
import numpy as np
from scipy.stats import rankdata


def _rank(score):
    return rankdata(-np.round(np.asarray(score, float), 10), method="min").astype(int)


# ---------------- TOPSIS ----------------
def topsis_excel(X, w):
    X, w = np.asarray(X, float), np.asarray(w, float)
    V = X * (w / w.max())
    d_pos = np.sqrt(((V - V.max(0)) ** 2).sum(1))
    d_neg = np.sqrt(((V - V.min(0)) ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        cc = np.where(d_pos + d_neg > 0, d_neg / (d_pos + d_neg), 0.0)
    return cc, _rank(cc)


def topsis(X, w):
    """TOPSIS standard (normalisation vectorielle), pour comparaison."""
    X, w = np.asarray(X, float), np.asarray(w, float)
    norm = np.sqrt((X ** 2).sum(0))
    norm[norm == 0] = 1
    V = X / norm * w
    d_pos = np.sqrt(((V - V.max(0)) ** 2).sum(1))
    d_neg = np.sqrt(((V - V.min(0)) ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        cc = np.where(d_pos + d_neg > 0, d_neg / (d_pos + d_neg), 0.0)
    return cc, _rank(cc)


# ---------------- PROMETHEE II ----------------
def promethee_excel(X, w, p: float = 1.0, q: float = 0.0):
    """PROMETHEE II, critère linéaire (q, p). Valeurs de l'Excel : q = 0, p = 1."""
    X, w = np.asarray(X, float), np.asarray(w, float)
    m = len(X)
    D = X[:, None, :] - X[None, :, :]                       # D[a, b, j] = x_aj - x_bj
    P = np.clip((D - q) / (p - q), 0, 1)
    pi = (P * w).sum(2)                                     # pi[a, b]
    phi = (pi.sum(1) - pi.sum(0)) / (m - 1)
    return phi, _rank(phi)


# ---------------- ELECTRE ----------------
def concordance_discordance(X, w):
    X, w = np.asarray(X, float), np.asarray(w, float)
    m = len(X)
    V = X * w                                               # valeurs pondérées (comme l'Excel)
    C = np.zeros((m, m)); Dm = np.zeros((m, m))
    for a in range(m):
        for b in range(m):
            if a == b:
                continue
            C[a, b] = w[X[a] >= X[b]].sum() / w.sum()
            diff = np.abs(V[a] - V[b])
            worse = X[a] < X[b]
            Dm[a, b] = diff[worse].max() / diff.max() if worse.any() and diff.max() > 0 else 0.0
    return C, Dm


def electre_excel(X, w):
    C, Dm = concordance_discordance(X, w)
    S = C * (1 - Dm)
    np.fill_diagonal(S, 0)
    score = S.sum(1) - S.sum(0)
    return score, _rank(score)


def electre_ii(X, w, c_plus=0.75, c_zero=0.65, c_minus=0.55, d1=0.25, d2=0.50):
    """ELECTRE II classique : surclassements fort et faible, distillations
    descendante et ascendante, rang final = moyenne des deux (puis rang 1 = meilleur)."""
    C, Dm = concordance_discordance(X, w)
    m = len(C)
    strong = np.zeros((m, m), bool); weak = np.zeros((m, m), bool)
    for a in range(m):
        for b in range(m):
            if a == b or C[a, b] < C[b, a]:
                continue
            if (C[a, b] >= c_plus and Dm[a, b] <= d2) or (C[a, b] >= c_zero and Dm[a, b] <= d1):
                strong[a, b] = True
            elif C[a, b] >= c_minus and Dm[a, b] <= d2:
                weak[a, b] = True

    def distill(descending: bool):
        rest, order = set(range(m)), []
        Sr, Wr = (strong, weak) if descending else (strong.T, weak.T)
        while rest:
            R = sorted(rest)
            nd = [a for a in R if not any(Sr[b, a] for b in R if b != a)] or R
            nd2 = [a for a in nd if not any(Wr[b, a] for b in nd if b != a)] or nd
            order.append(nd2)
            rest -= set(nd2)
        pos = np.zeros(m)
        for i, grp in enumerate(order):
            for a in grp:
                pos[a] = i + 1 if descending else len(order) - i
        return pos

    pos = (distill(True) + distill(False)) / 2
    return -pos, rankdata(pos, method="min").astype(int)


METHODS_EXCEL = {"TOPSIS": topsis_excel, "PROMETHEE II": promethee_excel, "ELECTRE (Excel)": electre_excel}


def excel_ranks(path):
    """Rangs calculés DANS l'Excel des auteurs : {cluster: {méthode: rangs}}."""
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True)
    col = lambda ws, c, r0: [ws[f"{c}{r}"].value for r in range(r0, r0 + 8)]
    return {k: {"TODIM": col(wb[f"Cluster {k}"], "U", 4),
                "TOPSIS": col(wb[f"Cluster {k}"], "Y", 16),
                "PROMETHEE II": col(wb[f"C{k} PROMETHEE II"], "AO", 16),
                "ELECTRE (Excel)": col(wb[f"C{k} ELECTRE II"], "AE", 4)} for k in range(8)}

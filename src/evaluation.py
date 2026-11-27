"""Comparaison de nos résultats avec ceux de l'article."""
import pandas as pd

_emb = None


def _embedder():
    global _emb
    if _emb is None:
        from sentence_transformers import SentenceTransformer
        _emb = SentenceTransformer("all-MiniLM-L6-v2")
    return _emb


def compare_types(our_types: pd.DataFrame, s2: pd.DataFrame, n_posts: int = 52,
                  thresholds=(0.5, 0.6, 0.7)):
    """Compare nos types (étape 1) aux 227 types de l'article (S2).

    Renvoie :
    - summary : dict de chiffres (une colonne du tableau comparatif)
    - ours    : nos types + type S2 le plus proche + similarité
    - theirs  : types S2 + notre type le plus proche + similarité
    """
    from sentence_transformers import util

    norm = lambda s: s.str.lower().str.strip()
    emb = _embedder()
    E_ours = emb.encode(our_types["type"].tolist(), convert_to_tensor=True)
    E_s2 = emb.encode(s2["type"].tolist(), convert_to_tensor=True)
    sim = util.cos_sim(E_ours, E_s2)

    ours = our_types.copy()
    ours["closest_S2"] = [s2["type"].iloc[i] for i in sim.argmax(dim=1).tolist()]
    ours["similarity"] = sim.max(dim=1).values.cpu().numpy().round(3)

    theirs = s2.copy()
    theirs["closest_ours"] = [our_types["type"].iloc[i] for i in sim.argmax(dim=0).tolist()]
    theirs["similarity"] = sim.max(dim=0).values.cpu().numpy().round(3)

    summary = {
        "nb types": len(ours),
        "nb types distincts": norm(ours["type"]).nunique(),
        "posts sans type": n_posts - ours["post_id"].nunique(),
        "types par post (sur 52)": round(len(ours) / n_posts, 2),
        "intitulés identiques à S2": len(set(norm(ours["type"])) & set(norm(s2["type"]))),
    }
    for t in thresholds:
        summary[f"nos types avec équivalent S2 (sim>={t})"] = f"{(ours.similarity >= t).mean():.0%}"
    for t in thresholds:
        summary[f"types S2 retrouvés (sim>={t})"] = f"{(theirs.similarity >= t).mean():.0%}"
    return summary, ours, theirs


def compare_categories(ours: pd.DataFrame, table1: pd.DataFrame) -> pd.DataFrame:
    """Pour chacune des 9 catégories de l'article, la catégorie la plus proche
    parmi les nôtres (similarité sur 'nom : description').

    Renvoie un tableau : catégorie article | notre catégorie la plus proche | similarité
    + une colonne 'unique' : False si notre catégorie est déjà prise par
    une autre catégorie de l'article (correspondance pas 1 pour 1).
    """
    from sentence_transformers import util

    txt = lambda df: (df["name"] + ": " + df["description"].fillna("")).tolist()
    emb = _embedder()
    sim = util.cos_sim(emb.encode(txt(table1), convert_to_tensor=True),
                       emb.encode(txt(ours), convert_to_tensor=True))
    best = sim.argmax(dim=1).tolist()
    out = pd.DataFrame({
        "article (Table 1)": table1["name"],
        "notre catégorie la plus proche": [ours["name"].iloc[j] for j in best],
        "similarité": sim.max(dim=1).values.cpu().numpy().round(3),
    })
    out["unique"] = ~out["notre catégorie la plus proche"].duplicated(keep=False)
    return out

"""Phase I, étape 3 : noter les 502 posts de S3 sur les 9 catégories (Box 3).

Deux variantes du prompt :
- "box3" : le prompt de l'article mot pour mot (réponse en tableau, à parser) ;
- "json" : Box 3 + une consigne de sortie JSON (plus facile à lire, mais ce
  n'est plus exactement le prompt de l'article : à signaler dans le rapport).
Les réponses passent par src.llm_client.ask, donc elles sont mises en cache.
"""
import json
import re

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.config import RAW, load_prompt
from src.llm_client import ask

CATS = [f"c{i}" for i in range(1, 10)]

# mots-clés pour reconnaître une catégorie quand le LLM ne donne pas son numéro
KEYWORDS = {
    "c1": ["safety and legal", "safety & legal", "safety"],
    "c2": ["harassment"],
    "c3": ["health"],
    "c4": ["social and political", "political", "discourse"],
    "c5": ["personal experience", "personal"],
    "c6": ["diversity", "rights advocacy"],
    "c7": ["misinformation"],
    "c8": ["ethical", "business"],
    "c9": ["expressions", "public engagement"],
}

JSON_SUFFIX = ('\n\nReturn ONLY a JSON object, without any other text, with the keys '
               '"1" to "9" (one per category) and the scores as numbers between 0 and 1, '
               'for example {"1": 0.0, "2": 0.35, ..., "9": 0.1}.')


# ---------- Données ----------

def load_s3(out_of_range: str = "keep") -> pd.DataFrame:
    """Les 502 posts de S3 + les notes de GPT-4 -> post_id, text, c1..c9.

    out_of_range : que faire des notes > 1 (4 valeurs dans S3)
      "keep"    : garder telles quelles (colonne 'out_of_range' = True)
      "divide"  : hypothèse « notes sur 10 » -> diviser par 10 ces valeurs
      "exclude" : retirer les posts concernés
    """
    df = pd.read_excel(RAW / "table_S3_scores_502.xlsx", header=None, skiprows=4)
    df = df.iloc[:, 1:11].dropna(how="all")
    df.columns = ["text"] + CATS
    df[CATS] = df[CATS].apply(pd.to_numeric, errors="coerce")
    df["text"] = df["text"].astype(str).str.strip()
    df.insert(0, "post_id", range(1, len(df) + 1))
    bad = (df[CATS] > 1).any(axis=1)
    df["out_of_range"] = bad
    if out_of_range == "divide":
        df[CATS] = df[CATS].where(df[CATS] <= 1, df[CATS] / 10)
    elif out_of_range == "exclude":
        df = df[~bad]
    return df.reset_index(drop=True)


def format_categories(table1: pd.DataFrame) -> str:
    """Les 9 catégories de la Table 1, une par ligne, comme dans l'article."""
    return "\n".join(f"Category {r.category_id}: {r.name} - {r.description}"
                     for r in table1.itertuples())


# ---------- Lecture de la réponse ----------

_NUM = re.compile(r"(?<![\d.])(?:0?\.\d+|[01](?:\.\d+)?)(?![\d.])")


def _cat_of(text: str):
    """Numéro de catégorie cité dans un bout de texte (ou None)."""
    t = text.lower().replace("**", "")
    m = re.search(r"(?:category|cat\.?)\s*(\d)\b", t)
    if m and 1 <= int(m.group(1)) <= 9:
        return f"c{m.group(1)}"
    m = re.match(r"^\s*(\d)\s*[.):-]?\s*$", t)          # cellule « 3 » ou « 3. »
    if m and 1 <= int(m.group(1)) <= 9:
        return f"c{m.group(1)}"
    for c, words in KEYWORDS.items():
        if any(w in t for w in words):
            return c
    return None


def parse_scores(response: str) -> dict:
    """Extrait les 9 notes d'une réponse du LLM -> {c1: .., ..., c9: ..} (NaN si absente).

    Formats gérés, dans cet ordre :
      1) objet JSON {"1": 0.2, ...} ou {"Safety and legal issues": 0.2, ...}
      2) tableau markdown | Category 1: Safety ... | 0.200 | justification |
      3) lignes « Category 1 (Safety ...): 0.200 » ou « - Safety ...: 0.2 »
    Si une catégorie apparaît plusieurs fois, on garde la première note trouvée.
    """
    out = {c: np.nan for c in CATS}

    # 1) JSON
    m = re.search(r"\{[^{}]*\}", response, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            for k, v in obj.items():
                c = _cat_of(f"category {k}" if str(k).strip().isdigit() else str(k))
                if c and np.isnan(out[c]):
                    out[c] = float(v)
            if not any(np.isnan(v) for v in out.values()):
                return out
        except (ValueError, TypeError):
            pass

    for line in response.splitlines():
        s = line.strip()
        if not s:
            continue
        # 2) ligne de tableau
        if s.startswith("|"):
            cells = [x.strip() for x in s.strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue                                   # séparateur
            for i, cell in enumerate(cells):
                c = _cat_of(cell)
                if c is None:
                    continue
                # numéro seul dans la 1re cellule -> le nom est dans la suivante
                rest = cells[i + 1:]
                for cell2 in rest:
                    if _cat_of(cell2) == c and not _NUM.fullmatch(cell2.replace("**", "").strip()):
                        continue                           # cellule du nom
                    n = _NUM.fullmatch(cell2.replace("**", "").strip())
                    if n:
                        if np.isnan(out[c]):
                            out[c] = float(n.group(0))
                        break
                break
            continue
        # 3) ligne « nom : note »
        if ":" in s or "–" in s or "-" in s:
            c = _cat_of(re.split(r"[:–]|\s-\s", s, maxsplit=1)[0])
            if c is None:
                continue
            tail = re.split(r"[:–]|\s-\s", s, maxsplit=1)[-1]
            tail = re.sub(r"category\s*\d", "", tail, flags=re.I)
            nums = _NUM.findall(tail.replace("**", ""))
            if nums and np.isnan(out[c]):
                out[c] = float(nums[0])
    return out


# ---------- Lancement ----------

def build_prompt(post: str, categories: str, variant: str = "box3") -> str:
    prompt = load_prompt("box3_score_post").format(categories=categories, post=post)
    return prompt + JSON_SUFFIX if variant == "json" else prompt


def run_step3(posts: pd.DataFrame, categories: str, variant: str = "box3",
              provider: str = "ollama", model: str | None = None,
              think: str = "low", task: str | None = None) -> pd.DataFrame:
    """Applique la Box 3 à chaque post -> post_id, c1..c9, n_found.

    task : dossier de cache ; par défaut 'step3_scores_<variant>'.
    Utiliser un nom différent par modèle (ex. 'step3_scores_box3_groq120b').
    """
    task = task or f"step3_scores_{variant}"
    rows = []
    for p in tqdm(posts.itertuples(), total=len(posts), desc=f"Étape 3 ({task})"):
        response = ask(build_prompt(p.text, categories, variant), task=task,
                       key=f"post_{p.post_id}", think=think, provider=provider, model=model)
        sc = parse_scores(response)
        rows.append({"post_id": p.post_id, **sc,
                     "n_found": int(sum(not np.isnan(v) for v in sc.values()))})
    return pd.DataFrame(rows)


# ---------- Comparaison avec GPT-4 (S3) ----------

def icc_a1(x, y) -> float:
    """ICC(2,1) de Shrout et Fleiss (accord absolu, 2 juges) entre deux séries."""
    Y = np.column_stack([x, y]).astype(float)
    n, k = Y.shape
    gm = Y.mean()
    msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def compare_scores(ours: pd.DataFrame, s3: pd.DataFrame, names=None) -> pd.DataFrame:
    """Une ligne par catégorie (+ 'Toutes') : accord entre nos notes et celles de S3."""
    from scipy.stats import pearsonr, spearmanr
    m = ours.merge(s3, on="post_id", suffixes=("_nous", "_gpt4"))
    rows = []
    for c in CATS + ["all"]:
        if c == "all":
            a = np.concatenate([m[f"{k}_nous"] for k in CATS])
            b = np.concatenate([m[f"{k}_gpt4"] for k in CATS])
        else:
            a, b = m[f"{c}_nous"].values, m[f"{c}_gpt4"].values
        ok = ~(np.isnan(a) | np.isnan(b))
        a, b = a[ok], b[ok]
        d = a - b
        rows.append({
            "catégorie": "Toutes" if c == "all" else (names[CATS.index(c)] if names is not None else c),
            "n": len(a),
            "pearson": pearsonr(a, b)[0],
            "spearman": spearmanr(a, b)[0],
            "ICC(2,1)": icc_a1(a, b),
            "écart moyen (nous - GPT-4)": d.mean(),
            "écart absolu moyen": np.abs(d).mean(),
            "% à 0,1 près": (np.abs(d) <= 0.1 + 1e-9).mean() * 100,
        })
    return pd.DataFrame(rows).round(3)

"""Phase I : étapes 1 (types), 2 (catégories), 3 (scores 0-1 des posts).

Étape 1 : on envoie chaque post avec le prompt de la Box 1 (mot pour mot),
puis on récupère les types de contenu sensible dans la réponse.
Dans l'exemple de l'article, GPT-4 répond par une liste numérotée dont
chaque élément commence par un titre en gras (**Content Removal**, ...) :
ces titres en gras sont les "types". 227 types / 52 posts ≈ 4,4 par post.
"""
import re

import pandas as pd
from tqdm.auto import tqdm

from src.config import load_prompt
from src.llm_client import ask


# ---------- Étape 1 ----------

def _clean(t: str) -> str:
    """Nettoie un intitulé : gras, ':' final, préfixe 'Disallowed Content:'."""
    t = t.replace("**", "").strip().strip(":").strip()
    t = re.sub(r"^disallowed content\s*:\s*", "", t, flags=re.I)
    return t.strip()


def parse_types(response: str) -> list[str]:
    """Extrait les types d'une réponse du LLM. Formats gérés :

    1) tableau markdown  : | 1 | **Titre** | exemple |      -> 2e colonne
    2) liste en gras     : 1. **Titre**: ...  /  - **Titre** /  ### 1. **Titre**
    3) liste simple      : 1. Titre: ...  /  - Titre
    Les lignes de tableau dont l'exemple vaut 'None' / 'N/A' sont ignorées.
    """
    types = []

    # 1) tableaux
    lines = response.splitlines()
    is_sep = lambda l: l.strip().startswith("|") and set(l.replace("|", "").strip()) <= set("-: ")
    for i, line in enumerate(lines):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.strip().startswith("|") and len(cells) >= 2:
            if is_sep(line) or (i + 1 < len(lines) and is_sep(lines[i + 1])):
                continue                           # séparateur ou ligne d'en-tête
            first, rest = (cells[1], cells[2:]) if cells[0].isdigit() else (cells[0], cells[1:])
            if rest and re.match(r"^(none|n/?a)\b", rest[0].replace("*", "").strip(), re.I):
                continue                           # catégorie listée mais absente du post
            types.append(first)

    # 2) listes avec titre en gras
    #    on privilégie la liste NUMÉROTÉE ; les puces ne servent que s'il n'y a
    #    pas de numéros (sinon on compterait deux fois un "résumé" final)
    if not types:
        types = re.findall(
            r"^\s*(?:#+\s*)?(?:\d+[.)]\s*\*\*|\*\*\d+[.)]\s*)(.+?)\*\*",
            response, flags=re.M)
    if not types:
        types = re.findall(r"^\s*[-*•]\s*\*\*(.+?)\*\*", response, flags=re.M)

    # 3) listes simples (numérotées d'abord, sinon puces)
    if not types:
        lines = (re.findall(r"^\s*\d+[.)]\s+(.+)$", response, flags=re.M)
                 or re.findall(r"^\s*[-*•]\s+(.+)$", response, flags=re.M))
        types = [re.split(r":|\s[-–—]\s", l, maxsplit=1)[0] for l in lines]

    clean = []
    for t in map(_clean, types):
        if t and len(t) <= 80 and t.lower() not in [c.lower() for c in clean]:
            clean.append(t)
    return clean


def run_step1(posts: pd.DataFrame, think: str = "low", provider: str = "ollama",
              model: str | None = None, task: str = "step1_types") -> pd.DataFrame:
    """Applique la Box 1 à chaque post -> une ligne par (post, type).

    task : dossier de cache. Utiliser un nom différent par modèle,
           ex. 'step1_types' (gpt-oss-20b) et 'step1_types_groq120b'.
    """
    template = load_prompt("box1_extract_types")
    rows = []
    for _, p in tqdm(posts.iterrows(), total=len(posts), desc=f"Étape 1 ({task})"):
        prompt = template.format(post=p["text"])
        response = ask(prompt, task=task, key=f"post_{p['post_id']}",
                       think=think, provider=provider, model=model)
        for t in parse_types(response):
            rows.append({"post_id": p["post_id"], "type": t})
    return pd.DataFrame(rows, columns=["post_id", "type"])


# ---------- Étape 2 ----------

def _parse_category_table(lines: list[str]) -> pd.DataFrame:
    """Lit un tableau markdown | (n°) | Nom | Description/Termes | ..."""
    is_sep = lambda l: set(l.replace("|", "").strip()) <= set("-: ")
    cats = []
    for i, line in enumerate(lines):
        if not line.strip().startswith("|") or is_sep(line):
            continue
        if i + 1 < len(lines) and is_sep(lines[i + 1]):
            continue                       # ligne d'en-tête
        cells = [c.replace("**", "").strip() for c in line.strip().strip("|").split("|")]
        if cells and re.fullmatch(r"\d+[.)]?", cells[0]):
            cells = cells[1:]
        if cells and cells[0]:
            name = re.sub(r"^\d+[.)]\s*", "", cells[0])
            cats.append({"name": name[:100],
                         "description": cells[1] if len(cells) > 1 else ""})
    df = pd.DataFrame(cats, columns=["name", "description"])
    return df.drop_duplicates("name").reset_index(drop=True)


def parse_categories(response: str) -> pd.DataFrame:
    """Extrait les catégories (nom + description) de la réponse du LLM.

    Formats gérés :
    - titres markdown   : ### 1. Nom   /  ## Cluster 1: Nom  / ### **Nom**
    - liste en gras     : 1. **Nom** : description
    - tableau markdown  : | Nom | description | ...
    La description = premier texte qui suit le nom (même ligne ou suivante),
    en ignorant les listes de types membres.
    """
    lines = response.splitlines()

    # 1) format tableau en priorité (s'il a au moins 3 lignes de données)
    table = _parse_category_table(lines)
    if len(table) >= 3:
        return table

    head = re.compile(
        r"^\s*(?:#{1,4}\s*|\d+[.)]\s*\*\*|\*\*\d+[.)]\s*)"
        r"(?:\d+[.)]\s*)?(?:(?:cluster|category|catégorie)\s*\d*\s*[:.\-–—]\s*)?"
        r"\**\s*(.+?)\s*\**\s*(?:[:\-–—]\s*(.*))?$", re.I)
    cats = []
    for i, line in enumerate(lines):
        if not re.match(r"^\s*(#{1,4}\s|\d+[.)]\s*\*\*|\*\*\d+[.)])", line):
            continue
        m = head.match(line)
        if not m:
            continue
        name = m.group(1).replace("**", "").strip(" :*")
        if not name or name.lower().startswith(("summary", "résumé", "overview", "how ", "note")):
            continue
        desc = (m.group(2) or "").replace("**", "").strip()
        if not desc:   # chercher une description dans les lignes suivantes
            for nxt in lines[i + 1:i + 4]:
                t = nxt.strip()
                if not t or re.match(r"^(#|\d+[.)]\s*\*\*)", t):
                    break
                t = re.sub(r"^[-*•]\s*", "", t.replace("**", ""))
                if re.match(r"^(description|definition|scope)\s*:", t, re.I):
                    desc = t.split(":", 1)[1].strip(); break
                if re.match(r"^(types?|includes?|members?|examples?)\s*[:(]", t, re.I):
                    continue
                if len(t) > 15 and not t.startswith("|"):
                    desc = t; break
        cats.append({"name": name[:100], "description": desc})
    if not cats:
        return table
    df = pd.DataFrame(cats, columns=["name", "description"])
    return df.drop_duplicates("name").reset_index(drop=True)


def dedup_types(types: list[str]) -> list[str]:
    """Retire les doublons (sans tenir compte de la casse), en gardant l'ordre."""
    seen, out = set(), []
    for t in types:
        k = t.lower().strip()
        if k not in seen:
            seen.add(k)
            out.append(t.strip())
    return out


# Garde-fous contre les boucles de répétition (observées avec gpt-oss-20b
# sur la longue liste de types) : réponse limitée + pénalité de répétition.
STEP2_OPTIONS = {"num_predict": 4096, "repeat_penalty": 1.15}


def run_step2(types: list[str], task: str, key: str = "all_types",
              think: str = "low", seed: int | None = None, dedup: bool = True,
              extra_options: dict | None = STEP2_OPTIONS) -> tuple[pd.DataFrame, str]:
    """Applique la Box 2 à la liste de types -> (catégories, réponse brute).

    types : liste des types (un par ligne dans le prompt)
    dedup : retirer les doublons avant l'envoi (recommandé)
    seed  : graine ; changer la graine = refaire un tirage (test de stabilité)
    """
    if dedup:
        types = dedup_types(types)
    template = load_prompt("box2_create_categories")
    prompt = template.format(types="\n".join(types))
    kwargs = {} if seed is None else {"seed": seed}
    response = ask(prompt, task=task, key=key if seed is None else f"{key}_seed{seed}",
                   think=think, num_ctx=16384, extra_options=extra_options, **kwargs)
    return parse_categories(response), response


def is_degenerate(response: str, max_repeat: int = 10) -> bool:
    """Détecte une boucle de répétition : un même segment répété > max_repeat fois."""
    parts = [p.strip() for p in re.split(r"[,\n|]", response) if len(p.strip()) > 3]
    if not parts:
        return False
    return pd.Series(parts).value_counts().iloc[0] > max_repeat

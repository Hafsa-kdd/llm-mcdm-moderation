"""Assistant de modération : un post -> 9 notes (LLM) -> profil (k-means) -> action (TODIM).

Lancer depuis la racine du projet :
    streamlit run app/streamlit_app.py

Mode « Coller un post » : nécessite GROQ_API_KEY (variable d'environnement en local,
« Secrets » sur Streamlit Community Cloud) ou un serveur Ollama local avec gpt-oss:20b.
Mode « Exemple de la base » : fonctionne sans LLM ni internet.
"""
import hashlib
import html
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import altair as alt
import numpy as np
import openpyxl
import pandas as pd
import streamlit as st

from src.config import RAW
from src.phase1_scoring import CATS, load_s3
from src.phase2_clustering import CAT_NAMES, ARTICLE_PROFILES, fit_kmeans, relative_profiles, match_to_article
from src.phase3_todim import ALTERNATIVES, todim, load_cluster_inputs, incomparable_pairs

st.set_page_config(page_title="Assistant de modération", layout="wide")

# Clé Groq : variable d'environnement en local, « Secrets » sur Streamlit Community Cloud.
# Elle n'est jamais écrite dans le code ni dans le dépôt GitHub.
if not os.environ.get("GROQ_API_KEY"):
    try:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass


def ollama_available(host="127.0.0.1", port=11434):
    """Ollama n'existe qu'en local : on ne le propose que si son serveur répond."""
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False

# ---------------------------------------------------------------------------
# Constantes d'affichage
# ---------------------------------------------------------------------------
BLUE, DARK, MUTED = "#1F4E9A", "#14213D", "#6A737D"
PROFILE_COLORS = {
    "Contentious": "#C0504D", "Bland": "#7D8796", "Benign": "#2E7D32", "Problematic": "#D9822B",
    "Abusive": "#9B1C1C", "Neutral": "#4A7FB5", "Engaging": "#7B4FA0", "Risk-laden": "#B8860B",
}
SEVERITY = {"forte": "#9B1C1C", "modérée": "#D9822B", "légère": "#2E7D32", "recours": "#4A7FB5"}
ACTIONS_FR = {   # nom affiché, explication, niveau de sévérité
    "Content Removal":    ("Suppression du contenu", "Le post est retiré du groupe.", "forte"),
    "Content Demotion":   ("Rétrogradation", "Le post reste visible mais est moins diffusé.", "légère"),
    "Account Suspension": ("Suspension du compte", "L'auteur est suspendu temporairement.", "forte"),
    "Permanent Bans":     ("Bannissement définitif", "L'auteur est exclu du groupe.", "forte"),
    "Warning Labels":     ("Étiquette d'avertissement", "Le post reste visible, précédé d'un avertissement.", "légère"),
    "Age Restrictions":   ("Restriction d'âge", "Le post n'est visible que par les adultes.", "modérée"),
    "Shadow Banning":     ("Shadow banning", "Le post n'est plus visible que par son auteur.", "modérée"),
    "Appeals Process":    ("Procédure d'appel", "La décision est soumise à un recours.", "recours"),
}
SHORT_CAT = ["Sécurité / légal", "Harcèlement", "Santé / bien-être", "Discours socio-politique",
             "Expériences personnelles", "Diversité / droits", "Désinformation",
             "Éthique / commerce", "Expressions publiques"]
MODES = ["Coller un post", "Exemple de la base"]

st.markdown(f"""
<style>
.block-container {{padding-top: 3.2rem; max-width: 1250px;}}
.hero {{position: relative; overflow: hidden; background: {DARK}; color: white;
        padding: 1.6rem 2rem 1.4rem 2rem; border-radius: 14px; margin-bottom: 1.4rem;}}
.hero:before {{content: ""; position: absolute; right: -60px; top: -80px; width: 280px; height: 280px;
        border-radius: 50%; background: {BLUE}; opacity: .55;}}
.hero:after {{content: ""; position: absolute; right: 140px; bottom: -110px; width: 200px; height: 200px;
        border-radius: 50%; background: #2F6BC7; opacity: .35;}}
.hero .kicker {{position: relative; z-index: 1; font-size: .75rem; letter-spacing: .14em;
        text-transform: uppercase; opacity: .75; margin-bottom: .3rem;}}
.hero h1 {{position: relative; z-index: 1; color: white; font-size: 2rem; margin: 0 0 .35rem 0; padding: 0;}}
.hero p {{position: relative; z-index: 1; margin: 0; opacity: .88; font-size: .97rem; max-width: 760px;}}
.pipeline {{position: relative; z-index: 1; display: flex; align-items: center; gap: .5rem;
        margin-top: 1.1rem; flex-wrap: wrap;}}
.pipe-step {{background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.28);
        padding: .4rem .85rem; border-radius: 8px; font-size: .84rem;}}
.pipe-step b {{display: inline-block; width: 1.25rem; height: 1.25rem; line-height: 1.25rem; text-align: center;
        border-radius: 50%; background: white; color: {DARK}; margin-right: .45rem; font-size: .75rem;}}
.pipe-arrow {{width: 22px; height: 2px; background: rgba(255,255,255,.5); position: relative;}}
.pipe-arrow:after {{content: ""; position: absolute; right: -1px; top: -4px; border-left: 7px solid rgba(255,255,255,.5);
        border-top: 5px solid transparent; border-bottom: 5px solid transparent;}}
.section-title {{display: flex; align-items: center; font-size: 1.15rem; font-weight: 700; color: {DARK};
        margin: .6rem 0 .7rem 0; border-bottom: 2px solid #E4E9F2; padding-bottom: .45rem;}}
.section-title .num {{display: inline-block; width: 1.8rem; height: 1.8rem; line-height: 1.8rem; text-align: center;
        border-radius: 6px; background: {BLUE}; color: white; margin-right: .6rem; font-size: .9rem;}}
.section-title .sub {{margin-left: auto; font-size: .8rem; font-weight: 500; color: {MUTED};}}
.kicker-dark {{font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; color: {MUTED}; margin-bottom: .2rem;}}
.profile-name {{font-size: 1.9rem; font-weight: 800; margin: 0 0 .25rem 0; line-height: 1.2;}}
.chip {{display: inline-block; padding: .28rem .7rem; margin: .15rem .3rem .15rem 0; border-radius: 6px;
        font-size: .8rem; background: #F3F6FB; color: #1F2A44; border-left: 3px solid {BLUE};}}
.status {{display: inline-flex; align-items: center; gap: .45rem; padding: .3rem .7rem; border-radius: 6px;
        font-size: .82rem; font-weight: 600; margin-top: .6rem;}}
.status .dot {{width: .6rem; height: .6rem; border-radius: 50%; display: inline-block;}}
.action-card {{position: relative; overflow: hidden; border-radius: 14px; padding: 1.3rem 1.5rem; color: white;}}
.action-card:after {{content: ""; position: absolute; right: -40px; bottom: -60px; width: 170px; height: 170px;
        border-radius: 50%; background: rgba(255,255,255,.12);}}
.action-card .label {{font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; opacity: .8;}}
.action-card .name {{font-size: 1.65rem; font-weight: 800; margin: .35rem 0 .2rem 0;}}
.action-card .desc {{opacity: .92; font-size: .93rem;}}
.sev {{display: inline-block; margin-top: .7rem; padding: .18rem .6rem; border-radius: 4px; font-size: .75rem;
        font-weight: 700; background: rgba(255,255,255,.92); text-transform: uppercase; letter-spacing: .06em;}}
.kv {{display: flex; justify-content: space-between; border-bottom: 1px dashed #E4E9F2; padding: .35rem 0;
        font-size: .88rem;}}
.kv span:first-child {{color: {MUTED};}}
.kv span:last-child {{font-weight: 600; color: {DARK};}}
.post-box {{background: #F6F8FA; border-left: 4px solid {BLUE}; padding: .75rem 1rem; border-radius: 6px;
        font-size: .92rem; max-height: 190px; overflow: auto; white-space: pre-wrap;}}
.raw-box {{background: #0F172A; color: #E2E8F0; font-family: ui-monospace, Menlo, Consolas, monospace;
        font-size: .78rem; padding: .8rem 1rem; border-radius: 8px; max-height: 300px; overflow: auto;
        white-space: pre-wrap;}}
.note {{background: #F3F6FB; border-left: 3px solid #4A7FB5; padding: .55rem .8rem; border-radius: 4px;
        font-size: .84rem; color: #1F2A44; margin-top: .6rem;}}
.muted {{color: {MUTED}; font-size: .85rem;}}
</style>
""", unsafe_allow_html=True)


def section(num, title, sub=""):
    st.markdown(f"<div class='section-title'><span class='num'>{num}</span>{title}"
                f"<span class='sub'>{sub}</span></div>", unsafe_allow_html=True)


def status(text, fg, bg):
    st.markdown(f"<div class='status' style='background:{bg};color:{fg}'>"
                f"<span class='dot' style='background:{fg}'></span>{text}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Modèles (chargés une seule fois)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    s3 = load_s3("divide")                                   # notes de GPT-4 (erreurs de saisie / 10)
    X = s3[CATS].values
    km = fit_kmeans(X, k=8)                                  # paramètres RapidMiner (config.yaml)
    mapping = match_to_article(relative_profiles(X, km.labels_))   # notre n° -> n° de l'article
    inputs = load_cluster_inputs(RAW / "calculation_mcdm.xlsx")    # matrices des modérateurs + poids
    ws = openpyxl.load_workbook(RAW / "calculation_mcdm.xlsx", data_only=True)["Cluster Description"]
    info = {k: {"name": ARTICLE_PROFILES[k][0],
                "description": ws.cell(3 + k, 4).value,
                "criteria": [ws.cell(3 + k, c).value for c in (5, 6, 7)]} for k in range(8)}
    # distance de chaque post d'entraînement à son centroïde -> seuil « post atypique » (95e centile)
    d_own = km.transform(X).min(axis=1)
    thresholds = {c: float(np.quantile(d_own[km.labels_ == c], 0.95)) for c in range(8)}
    sizes = {mapping[c]: int((km.labels_ == c).sum()) for c in range(8)}
    return s3, km, mapping, inputs, info, thresholds, sizes


s3, km, MAPPING, INPUTS, INFO, THRESH, SIZES = load_models()
CENTROIDS = {MAPPING[c]: km.cluster_centers_[c] for c in range(8)}


def score_with_llm(text, provider, variant):
    from src.data_loader import load_table1
    from src.phase1_scoring import format_categories, build_prompt, parse_scores
    from src.llm_client import ask
    prompt = build_prompt(text, format_categories(load_table1()), variant)
    key = hashlib.md5(prompt.encode()).hexdigest()[:12]
    resp = ask(prompt, task=f"app_{variant}_{provider}", key=key, provider=provider)
    sc = parse_scores(resp)
    missing = [CAT_NAMES[i] for i, c in enumerate(CATS) if np.isnan(sc[c])]
    return np.nan_to_num(np.array([sc[c] for c in CATS], float)), resp, missing


# ---------------------------------------------------------------------------
# En-tête
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero">
  <div class="kicker">Outil d'aide à la décision · Modération de contenu</div>
  <h1>Assistant de modération</h1>
  <p>Analyse d'une publication sensible et recommandation d'une action de modération, selon le cadre
     de Fuentes <i>et al.</i> (2026), qui combine un modèle de langage, un <i>k</i>-means et la méthode TODIM.</p>
  <div class="pipeline">
    <div class="pipe-step"><b>1</b>Notation par le LLM</div><div class="pipe-arrow"></div>
    <div class="pipe-step"><b>2</b>Profil par <i>k</i>-means</div><div class="pipe-arrow"></div>
    <div class="pipe-step"><b>3</b>Décision par TODIM</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("#### Source du post")
    mode = st.radio("Source du post", MODES, label_visibility="collapsed",
                    help="« Coller un post » interroge un LLM. « Exemple de la base » fonctionne hors ligne.")
    if mode == MODES[0]:
        st.markdown("#### Modèle de langage")
        providers = ["groq", "ollama"] if ollama_available() else ["groq"]
        provider = st.selectbox("Modèle", providers, label_visibility="collapsed",
                                format_func=lambda p: {"groq": "Groq · gpt-oss-120b (API)",
                                                       "ollama": "Ollama · gpt-oss-20b (local)"}[p])
        variant = st.selectbox("Format du prompt", ["box3", "json"],
                               format_func=lambda v: {"box3": "Prompt de l'article (Box 3)",
                                                      "json": "Sortie JSON imposée"}[v])
    st.divider()
    st.markdown("<div class='muted'><b>Données</b><br>502 publications notées par GPT-4 (Table S3) · "
                "matrices d'évaluation de deux modérateurs (classeur des auteurs).<br><br>"
                "Reproduction de N. Fuentes <i>et al.</i>, <i>Computers, Materials &amp; Continua</i> 86(1), "
                "2026.<br>EMI · Outils d'aide à la décision · 2026-2027</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Étape 1 : notes du post
# ---------------------------------------------------------------------------
section(1, "Analyse du post", {"Coller un post": "notes attribuées par le LLM",
                               "Exemple de la base": "notes attribuées par GPT-4 dans l'article"}[mode])
scores, raw = None, None

with st.container(border=True):
    if mode == MODES[0]:
        text = st.text_area("Publication à analyser", height=140,
                            placeholder="Collez ici le texte d'une publication…")
        if st.button("Analyser le post", type="primary", disabled=not text.strip()):
            try:
                with st.spinner("Le LLM note le post sur les 9 catégories…"):
                    sc, resp, missing = score_with_llm(text, provider, variant)
                st.session_state.update(llm_scores=sc, llm_resp=resp, llm_missing=missing)
            except Exception as e:                       # clé absente, serveur injoignable…
                st.error(f"Impossible d'interroger le LLM : {e}")
        if "llm_scores" in st.session_state:
            scores, raw = st.session_state.llm_scores, st.session_state.llm_resp
            if st.session_state.llm_missing:
                st.warning("Notes illisibles, mises à 0 : " + ", ".join(st.session_state.llm_missing))

    elif mode == MODES[1]:
        q = st.text_input("Rechercher dans les 502 publications", placeholder="ex. scam, teacher, vaccine…")
        pool = s3[s3.text.str.contains(q, case=False, regex=False)] if q else s3
        if pool.empty:
            st.info("Aucune publication ne contient ce mot.")
        else:
            pid = st.selectbox(f"{len(pool)} publication(s)", pool.post_id.tolist(),
                               format_func=lambda i: f"#{i} — " + s3.loc[s3.post_id == i, 'text'].iloc[0][:90].replace("\n", " ") + "…")
            row = s3.loc[s3.post_id == pid].iloc[0]
            scores = row[CATS].values.astype(float)
            st.markdown(f"<div class='post-box'>{html.escape(row['text'])}</div>", unsafe_allow_html=True)


if scores is None:
    st.markdown("<div class='note'>Collez une publication et lancez l'analyse pour obtenir son profil "
                "et l'action recommandée.</div>", unsafe_allow_html=True)
    st.stop()

# Notes + réponse brute du LLM
c_scores, c_raw = st.columns([1, 1.15], gap="large") if raw else (st.container(), None)
with c_scores, st.container(border=True):
    st.markdown("**Notes du post sur les 9 catégories**")
    tbl = pd.DataFrame({"Catégorie": SHORT_CAT, "Note": scores})
    st.dataframe(tbl, hide_index=True, width="stretch", height=360,
                 column_config={"Note": st.column_config.ProgressColumn("Note", min_value=0.0, max_value=1.0,
                                                                        format="%.2f")})
if raw:
    with c_raw, st.container(border=True):
        st.markdown("**Réponse brute du LLM**")
        st.markdown(f"<div class='raw-box'>{html.escape(raw)}</div>", unsafe_allow_html=True)
        st.markdown("<div class='note'>Les profils ont été construits à partir des notes de GPT-4. Les modèles "
                    "ouverts notent en moyenne plus bas, en particulier les expériences personnelles et les "
                    "expressions publiques, ce qui oriente certains posts vers les profils les plus calmes.</div>",
                    unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Étape 2 : profil (k-means)
# ---------------------------------------------------------------------------
ours = int(km.predict(scores.reshape(1, -1))[0])
k = MAPPING[ours]
prof = INFO[k]
color = PROFILE_COLORS[prof["name"]]
dist = km.transform(scores.reshape(1, -1))[0]
order_d = np.argsort(dist)
d1, d2 = dist[order_d[0]], dist[order_d[1]]
second = INFO[MAPPING[int(order_d[1])]]["name"]
atypical = d1 > THRESH[ours]
ambiguous = (d2 - d1) / d2 < 0.10

section(2, "Profil du post", "k-means, k = 8, entraîné sur les 502 publications")
left, right = st.columns([1, 1.25], gap="large")

with left, st.container(border=True):
    st.markdown(f"<div style='height:6px;background:{color};border-radius:4px;margin-bottom:.8rem'></div>"
                f"<div class='kicker-dark'>Cluster {k} · {SIZES[k]} publications de la base</div>"
                f"<div class='profile-name' style='color:{color}'>{prof['name']}</div>"
                f"<p style='font-size:.92rem;margin:.3rem 0 .8rem 0'>{prof['description']}</p>",
                unsafe_allow_html=True)
    st.markdown("**Critères de décision de ce profil**")
    st.markdown("".join(f"<span class='chip' style='border-left-color:{color}'>{c}</span>"
                        for c in prof["criteria"]), unsafe_allow_html=True)
    if atypical:
        status("Post atypique : relecture humaine conseillée", "#9B1C1C", "#FDECEA")
    elif ambiguous:
        status("Affectation ambiguë", "#8A5300", "#FFF4E5")
    else:
        status("Affectation nette", "#1B5E20", "#E8F5E9")
    st.markdown(f"<div style='margin-top:.6rem'>"
                f"<div class='kv'><span>Distance au profil</span><span>{d1:.2f}</span></div>"
                f"<div class='kv'><span>Seuil « atypique » (95e centile)</span><span>{THRESH[ours]:.2f}</span></div>"
                f"<div class='kv'><span>Profil suivant</span><span>{second} ({d2:.2f})</span></div></div>",
                unsafe_allow_html=True)

with right, st.container(border=True):
    st.markdown("**Notes du post comparées au centre du profil**")
    df = pd.DataFrame({"Catégorie": SHORT_CAT, "Post": scores, "Profil": CENTROIDS[k]})
    bars = alt.Chart(df).mark_bar(color=BLUE, cornerRadiusEnd=3, height=14).encode(
        x=alt.X("Post:Q", scale=alt.Scale(domain=[0, 1]), title="note (0 à 1)"),
        y=alt.Y("Catégorie:N", sort=SHORT_CAT, title=None, axis=alt.Axis(labelLimit=220)),
        tooltip=["Catégorie", alt.Tooltip("Post:Q", format=".2f"), alt.Tooltip("Profil:Q", format=".2f")])
    ticks = alt.Chart(df).mark_tick(color=color, thickness=3, size=20).encode(
        x="Profil:Q", y=alt.Y("Catégorie:N", sort=SHORT_CAT))
    st.altair_chart((bars + ticks).properties(height=300), width="stretch")
    st.caption(f"Barres : notes du post · traits colorés : centre du profil {prof['name']}.")

# ---------------------------------------------------------------------------
# Étape 3 : décision (TODIM)
# ---------------------------------------------------------------------------
X, w0, theta0, _ = INPUTS[k]
section(3, "Action recommandée", "TODIM sur la matrice des modérateurs du profil")

with st.container(border=True):
    st.markdown("**Paramètres de TODIM** "
                "<span class='muted'>— valeurs de l'article par défaut, modifiables pour tester la robustesse</span>",
                unsafe_allow_html=True)
    cols = st.columns(4)
    theta = cols[0].slider("θ (atténuation des pertes)", 0.1, 5.0, float(theta0), 0.1)
    w = np.array([cols[j + 1].slider(prof["criteria"][j], 0.0, 1.0, float(w0[j]), 0.05, key=f"w{k}{j}")
                  for j in range(3)])
    w = w / w.sum() if w.sum() > 0 else np.asarray(w0, float)
    st.caption("Poids renormalisés : " + " · ".join(f"{x:.2f}" for x in w)
               + f"  |  valeurs de l'article : {' · '.join(f'{x:g}' for x in w0)}, θ = {theta0:g}")

_, xi, rank = todim(X, w, theta)
_, _, rank_ref = todim(X, w0, theta0)
res = pd.DataFrame({"action": ALTERNATIVES, "rang": rank, "ξ": xi}).sort_values(["rang", "action"])
best = res.iloc[0]["action"]
tied = res[res.rang == 1].action.tolist()
name_fr, desc_fr, sev = ACTIONS_FR[best]
changed = not np.array_equal(rank, rank_ref)
n_pairs = len(incomparable_pairs(X))

a_left, a_right = st.columns([1, 1.25], gap="large")
with a_left:
    st.markdown(f"<div class='action-card' style='background:linear-gradient(135deg,{color} 0%,{DARK} 130%)'>"
                f"<div class='label'>Action recommandée</div><div class='name'>{name_fr}</div>"
                f"<div class='desc'>{desc_fr}</div>"
                f"<span class='sev' style='color:{SEVERITY[sev]}'>sévérité : {sev}</span></div>",
                unsafe_allow_html=True)
    if len(tied) > 1:
        st.warning("Ex aequo en tête : " + ", ".join(ACTIONS_FR[a][0] for a in tied))
    alt2 = res[res.rang > 1].iloc[0]["action"]
    st.markdown(f"<div style='margin-top:.9rem'>"
                f"<div class='kv'><span>Alternative suivante</span><span>{ACTIONS_FR[alt2][0]}</span></div>"
                f"<div class='kv'><span>Paires d'actions en arbitrage</span><span>{n_pairs} / 28</span></div>"
                f"<div class='kv'><span>Classement par rapport aux paramètres de l'article</span>"
                f"<span style='color:{'#9B1C1C' if changed else '#1B5E20'}'>{'modifié' if changed else 'inchangé'}</span></div>"
                f"</div>", unsafe_allow_html=True)
    if n_pairs == 0:
        st.markdown("<div class='note'>Aucune paire d'actions n'est en arbitrage dans ce profil : le classement "
                    "est fixé par dominance et ne dépend ni des poids ni de θ.</div>", unsafe_allow_html=True)

with a_right, st.container(border=True):
    st.markdown("**Classement des 8 actions** <span class='muted'>(dominance normalisée ξ, 1 = meilleure)</span>",
                unsafe_allow_html=True)
    res["libellé"] = res.action.map(lambda a: ACTIONS_FR[a][0])
    res["meilleure"] = res.rang == 1
    order = res["libellé"].tolist()
    chart = alt.Chart(res).mark_bar(cornerRadiusEnd=3, height=16).encode(
        x=alt.X("ξ:Q", scale=alt.Scale(domain=[0, 1.08]), title="ξ"),
        y=alt.Y("libellé:N", sort=order, title=None, axis=alt.Axis(labelLimit=240)),
        color=alt.condition("datum.meilleure", alt.value(color), alt.value("#C9D3E3")),
        tooltip=[alt.Tooltip("libellé:N", title="action"), "rang:Q", alt.Tooltip("ξ:Q", format=".3f")])
    labels = chart.mark_text(align="left", dx=5, fontSize=11).encode(
        text=alt.Text("rang:Q", format="d"), color=alt.value(DARK))
    st.altair_chart((chart + labels).properties(height=300), width="stretch")
    st.caption("Le nombre à droite de chaque barre est le rang ; les ex aequo partagent le même rang.")

# Matrice des modérateurs
with st.container(border=True):
    st.markdown("**Matrice d'évaluation des modérateurs pour ce profil**")
    m = pd.DataFrame(X, index=[ACTIONS_FR[a][0] for a in ALTERNATIVES],
                     columns=[f"{c} (w = {wi:.2f})" for c, wi in zip(prof["criteria"], w)])
    st.dataframe(m, width="stretch",
                 column_config={c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.2f")
                                for c in m.columns})
    zero_cols = int((X == 0).all(axis=0).sum())
    st.caption("Notes attribuées par deux modérateurs à chaque action, pour chaque critère du profil "
               "(source : classeur des auteurs). TODIM compare les actions deux à deux, critère par critère."
               + (f" Ici, {zero_cols} critère(s) sur 3 valent 0 pour toutes les actions : seuls les autres "
                  "départagent les actions." if zero_cols else ""))

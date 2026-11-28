"""
app.py — Interface web du projet « Swarm de Trading Quantitatif & Gestion du Risque » (Streamlit).

Lancement (depuis le dossier du projet, après `python run_all.py`) :
    streamlit run app.py        (ou : python app.py, ou le bouton ▶ Run de VS Code)
Le navigateur s'ouvre sur http://localhost:8501

Pages :
    1. Accueil            — objectif, architecture, modèles, chiffres clés
    2. Données (EDA)      — prix, rendements, volatilité d'un titre
    3. Agent Sentiment    — tester Naive Bayes sur une phrase ; titres et sentiment d'un jour
    4. Agent Technique    — p_up du réseau récurrent pour un titre et une période
    5. Agent Risque       — p_risk, niveau, taille maximale et facteurs explicatifs
    6. Simulation swarm   — messages échangés par les 6 agents un jour donné + décisions motivées
    7. Backtest           — rejouer une stratégie (paramètres modifiables) et la comparer au Buy & Hold
    8. Résultats          — tableaux et graphiques produits par le pipeline
L'interface n'entraîne aucun modèle : elle charge ceux de models/ (produits par run_all.py).
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Lancement direct avec « python app.py » (bouton ▶ Run de VS Code) : on relance via Streamlit.
if __name__ == "__main__" and not st.runtime.exists():
    from streamlit.web import cli as stcli
    sys.argv = ["streamlit", "run", str(Path(__file__).resolve())]
    sys.exit(stcli.main())

from src import config as C

st.set_page_config(page_title="Swarm de Trading — Interface", page_icon="📈", layout="wide")
T, F = C.TAB_DIR, C.FIG_DIR
BH, TS, TSE, TR, OV, SW = ("Buy & Hold (équipondéré)", "Technique seul", "Technique + Sentiment",
                           "Technique + Risque", "Overlay risque seul", "Swarm complet")
VARIANTS = {  # mêmes définitions que scripts/s05_backtest.py
    BH: dict(mode="buy_hold"), TS: dict(use_sentiment=False, use_risk=False), TSE: dict(use_sentiment=True, use_risk=False),
    TR: dict(use_sentiment=False, use_risk=True), OV: dict(mode="risk_overlay"), SW: dict(use_sentiment=True, use_risk=True),
}
PERIODS = {"Validation 2013": (C.VAL_START, C.VAL_END), "Test 2014-01 → 2016-06 (avec news)": (C.TEST_START, C.TEST_END),
           "Test 2 2016-07 → 2020-03 (sans news, COVID)": (C.OOS2_START, C.OOS2_END)}
COLORS = {"AAPL": "#2E5A88", "MSFT": "#D1495B", "AMZN": "#EDAE49", "GOOG": "#00798C", "NVDA": "#66A182", "INTC": "#8D6A9F", "QQQ": "#30343F"}


# ------------------------------------------------------------------ chargement (mis en cache)
def check_ready():
    needed = [C.DATA_PROC / "panel.parquet", C.MODELS_DIR / "decision_params.json", C.TAB_DIR / "backtest_test.csv"]
    missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
    if missing:
        st.error("Les modèles et résultats n'existent pas encore. Lancez d'abord `python run_all.py` "
                 "dans le dossier du projet (≈ 5 minutes), puis rechargez cette page.\n\nFichiers manquants : " + ", ".join(missing))
        st.stop()


@st.cache_resource(show_spinner="Chargement des modèles et des agents…")
def load_artifacts():
    from src.agents.orchestrator import SwarmArtifacts
    from src.agents.sentiment_agent import NewsSentimentAgent
    from src.agents.base import MessageBus
    art = SwarmArtifacts.load()
    days = pd.DatetimeIndex(sorted(art.panel.date.unique()))
    sent_agent = NewsSentimentAgent(MessageBus(), art.sent_model, art.headlines, days, art.sent_name)
    return art, sent_agent, {}   # {} = cache partagé des prédictions techniques


@st.cache_data
def load_panel():
    return pd.read_parquet(C.DATA_PROC / "panel.parquet")


@st.cache_data
def table(name, **kw):
    return pd.read_csv(T / f"{name}.csv", **kw)


def trading_days(start="2013-01-01", end="2020-03-31"):
    p = load_panel()
    d = p.groupby("date").ticker.nunique()
    d = d[d == len(C.TICKERS)].index
    return d[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))]


def pct(x, d=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f} %".replace(".", ",")


def num(x, d=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace(".", ",")


def kpi(col, label, value, note=None):
    """Indicateur chiffré + note explicative (sans flèche de variation trompeuse)."""
    col.metric(label, value)
    if note:
        col.caption(note)


def pick_date(label, default, start="2013-01-02", end="2020-03-31", key=None):
    days = trading_days(start, end)
    d = st.date_input(label, value=pd.Timestamp(default).date(), min_value=days[0].date(), max_value=days[-1].date(), key=key)
    d = pd.Timestamp(d)
    if d not in days:               # se recaler sur le jour de bourse précédent
        prev = days[days <= d]
        d = prev[-1] if len(prev) else days[0]
        st.caption(f"Ce n'est pas un jour de bourse : utilisation du {d.date()}.")
    return d


@st.cache_data(show_spinner="Prévision de volatilité par le réseau…")
def vol_forecast_series(tick, start, end):
    """Amélioration v3 : volatilité des 10 prochains jours prévue par le LSTM/RNN, jour par jour."""
    from src.agents.technical_agent import TechnicalAnalysisAgent
    from src.agents.base import MessageBus
    art, _, _ = load_artifacts()
    if not art.vol_models:
        return pd.DataFrame()
    ag = TechnicalAnalysisAgent(MessageBus(), art.tech_models, art.tech_scaler, art.tech_calib, art.tech_cell, None, art.vol_models, art.vol_scale)
    g = load_panel().query("ticker == @tick").sort_values("date").reset_index(drop=True)
    X = g[C.TECH_FEATURES].to_numpy(float)
    rows = []
    for i in g.index[(g.date >= pd.Timestamp(start)) & (g.date <= pd.Timestamp(end))]:
        if i < C.SEQ_LEN - 1:
            continue
        out = ag.predict(X[i - C.SEQ_LEN + 1:i + 1])
        if out is not None:
            rows.append({"date": g.date[i], "prévue (LSTM/RNN)": out[2], "passée 20 j": g.vol_20[i],
                         "réalisée 10 j suivants": float(np.exp(g.y_logvol[i])) if not np.isnan(g.y_logvol[i]) else np.nan})
    return pd.DataFrame(rows)


def run_swarm(variant, start, end, params, record_date=None, record_ticker=None):
    from src.agents.orchestrator import Swarm
    art, sent_agent, tech_cache = load_artifacts()
    flt = None
    if record_date is not None:
        flt = lambda m: m.date == record_date and (m.ticker in (None, record_ticker))
    sw = Swarm(art, **VARIANTS[variant], **params, sentiment_agent=sent_agent, tech_cache=tech_cache,
               record=record_date is not None, record_filter=flt)
    hist = sw.run(start, end)
    return sw, hist


# ------------------------------------------------------------------ barre latérale
check_ready()
st.sidebar.title("📈 Swarm de Trading")
st.sidebar.caption("Système multi-agents — trading quantitatif & gestion du risque")
PAGES = ["🏠 Accueil", "📊 Données (EDA)", "💬 Agent Sentiment", "📉 Agent Technique", "🛡️ Agent Risque",
         "🤖 Simulation du swarm", "🧪 Backtest interactif", "📁 Résultats"]
page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.markdown("**Modèles utilisés**\n- Sentiment : Naive Bayes *(vs Transformer)*\n- Technique : RNN *(vs LSTM)* — direction **et** volatilité\n"
                    "- Risque : régression logistique + taille selon la volatilité prévue\n- Décision : règle de fusion + durée min. de détention (calibrées sur 2013)")
st.sidebar.caption("Projet pédagogique — pas un conseil en investissement.")


# ------------------------------------------------------------------ 1. Accueil
if page == PAGES[0]:
    st.title("Swarm de Trading Quantitatif & Gestion du Risque")
    st.markdown("Six **agents** spécialisés décident chaque jour **BUY / SELL / HOLD** sur AAPL, MSFT, AMZN, GOOG, NVDA et INTC. "
                "Ils ne s'appellent jamais directement : ils communiquent **uniquement par messages** via un bus *publish/subscribe*.")
    bt, bt2 = table("backtest_test", index_col=0), table("backtest_test2", index_col=0)
    sc = table("sentiment_comparison", index_col=0)
    tc = pd.read_csv(T / "technical_comparison.csv", header=[0, 1], index_col=0)
    rm = table("risk_metrics")
    c = st.columns(4)
    kpi(c[0], "Sentiment — F1-macro (Naive Bayes)", num(sc.loc["Naive Bayes (TF-IDF)", "F1 macro"], 3),
        f"Transformer : {num(sc.loc['Transformer léger', 'F1 macro'], 3)}")
    kpi(c[1], "Technique — AUC test (RNN)", num(tc.loc["RNN ensemble", ("AUC", "test")], 3), "0,5 = hasard")
    r_auc = rm[(rm.Modèle == "LogReg sans sentiment") & (rm.Bloc == "test")].AUC.item()
    kpi(c[2], "Risque — AUC test (logistique)", num(r_auc, 3), "le plus prédictif")
    kpi(c[3], "Max drawdown test 2 (swarm)", pct(bt2.loc[SW, "Max Drawdown"]), f"Buy & Hold : {pct(bt2.loc[BH, 'Max Drawdown'])}")
    st.image(str(F / "arch_01_architecture.png"), caption="Architecture : 6 agents reliés par un MessageBus", width="stretch")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Les agents")
        st.markdown("""
| Agent | Rôle | Modèle |
|---|---|---|
| MarketData | prix → 20 indicateurs (sans le futur) | — |
| Sentiment | titres de la veille → score | **Naive Bayes** |
| Technique | 30 derniers jours → P(hausse) | **RNN** (×3) |
| Risque | P(forte baisse), taille max, frein | **Régression logistique** |
| Décision | fusion → BUY / SELL / HOLD | règle calibrée |
| Portefeuille | exécution, frais, valeur | — |""")
    with col2:
        st.subheader("Message clé")
        st.info("**Il est plus facile de contrôler le risque que de prévoir le rendement.** Les modèles de prix sont au niveau du hasard "
                "hors échantillon, tandis que la gestion du risque divise le drawdown maximal par 2 à 4.")
        st.subheader("Protocole sans fuite de données")
        st.markdown("- Découpage chronologique + embargo de 10 jours\n- Labels invisibles pour les agents\n"
                    "- News du jour J utilisées à J+1\n- Tous les choix faits sur la validation 2013\n- Frais de 10 pb par transaction")


# ------------------------------------------------------------------ 2. Données
elif page == PAGES[1]:
    st.title("📊 Données et exploration")
    from src.data.loader import load_price
    c1, c2 = st.columns([1, 3])
    tick = c1.selectbox("Titre", C.TICKERS + [C.BENCHMARK])
    yrs = c1.slider("Période", 2005, 2020, (2005, 2020))
    px = load_price(tick).loc[f"{yrs[0]}-01-01":f"{yrs[1]}-12-31"]
    df = px.reset_index().rename(columns={"Date": "date", "index": "date"})
    df["date"] = pd.to_datetime(df.iloc[:, 0])
    r = np.log(px.close).diff()
    c1.metric("Rendement total", pct(px.close.iloc[-1] / px.close.iloc[0] - 1, 0))
    c1.metric("Volatilité annualisée", pct(r.std() * np.sqrt(252)))
    c1.metric("Pire journée", pct(r.min()))
    kpi(c1, "Kurtosis (excès)", num(r.kurt(), 1), "0 pour une loi normale")
    base = alt.Chart(df).encode(x=alt.X("date:T", title=None))
    c2.altair_chart(base.mark_line(color=COLORS[tick]).encode(y=alt.Y("close:Q", title="Prix ajusté ($)", scale=alt.Scale(type="log"))).properties(
        height=280, title=f"{tick} — prix ajusté (échelle log)"), width="stretch")
    vol = pd.DataFrame({"date": r.index, "vol": r.rolling(60).std().values * np.sqrt(252), "ret": r.values}).dropna()
    c2.altair_chart(alt.Chart(vol).mark_area(color="#D1495B", opacity=0.6).encode(x=alt.X("date:T", title=None), y=alt.Y("vol:Q", title="Volatilité 60 j", axis=alt.Axis(format="%"))).properties(
        height=160, title="Volatilité glissante : les périodes agitées se regroupent"), width="stretch")
    c2.altair_chart(alt.Chart(vol).mark_bar(color=COLORS[tick]).encode(x=alt.X("ret:Q", bin=alt.Bin(maxbins=120), title="Rendement journalier"), y=alt.Y("count()", title="Nombre de jours")).properties(
        height=200, title="Distribution des rendements (queues épaisses)"), width="stretch")
    st.subheader("Statistiques des 7 titres (2005-2020)")
    st.dataframe(table("eda_return_stats", index_col=0).round(3), width="stretch")
    st.subheader("Découpage chronologique")
    st.dataframe(table("eda_splits", index_col=0), width="stretch")


# ------------------------------------------------------------------ 3. Sentiment
elif page == PAGES[2]:
    st.title("💬 Agent Sentiment — Naive Bayes")
    art, sent_agent, _ = load_artifacts()
    st.markdown("Le modèle a appris sur les **phrases annotées** (FinancialPhraseBank). Écrivez une phrase financière en anglais :")
    ex = ["Operating profit rose to EUR 13.1 mn from EUR 8.7 mn", "The company issued a profit warning", "Net sales decreased by 12 %",
          "The annual general meeting will be held on Monday", "Profit did not rise"]
    choice = st.selectbox("Exemples", ["(écrire ma phrase)"] + ex)
    text = st.text_input("Phrase", value="" if choice.startswith("(") else choice, placeholder="ex. Quarterly sales increased by 8 %")
    if text.strip():
        P = art.sent_model.predict_proba([text])[0]
        labs = ["négatif", "neutre", "positif"]
        k = int(P.argmax())
        st.markdown(f"### Prédiction : **{labs[k]}**  ({pct(P[k], 0)})")
        dfp = pd.DataFrame({"classe": labs, "probabilité": P})
        st.altair_chart(alt.Chart(dfp).mark_bar().encode(x=alt.X("probabilité:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                        y=alt.Y("classe:N", sort=labs, title=None), color=alt.Color("classe:N", scale=alt.Scale(domain=labs, range=["#D1495B", "#9AA5B1", "#66A182"]), legend=None)).properties(height=150),
                        width="stretch")
        if "not" in text.lower().split():
            st.warning("Attention : Naive Bayes ignore l'ordre des mots (« sac de mots »), il comprend mal les négations comme « not ».")
    st.divider()
    st.subheader("Le sentiment d'un jour de bourse")
    d = pick_date("Jour de bourse (titres disponibles jusqu'au 05/07/2016)", "2015-08-24", "2008-09-02", "2016-07-05", key="sentdate")
    info = sent_agent.compute(d)
    if not info["available"]:
        st.info("Pas de titres pour ce jour (les news s'arrêtent en juillet 2016) : l'agent publie available = False.")
    else:
        c = st.columns(3)
        c[0].metric("Titres utilisés (publiés avant ce jour)", info["n_headlines"])
        c[1].metric("Sentiment moyen P(pos) − P(neg)", num(info["sent_mean"], 3))
        c[2].metric("z-score sur 60 jours", num(info["sent_z"], 2))
        texts = sent_agent._groups.get(d, [])
        P = art.sent_model.predict_proba(texts)
        hd = pd.DataFrame({"Titre": texts, "P(neg)": P[:, 0], "P(neu)": P[:, 1], "P(pos)": P[:, 2],
                           "Classe": np.array(["négatif", "neutre", "positif"])[P.argmax(1)]}).round(3)
        st.dataframe(hd, width="stretch", hide_index=True)
    ds = pd.read_parquet(C.DATA_PROC / "daily_sentiment.parquet").query("available")
    ds["moyenne 20 j"] = ds.sent_mean.rolling(20).mean()
    st.altair_chart(alt.Chart(ds).mark_line(color="#D1495B").encode(x=alt.X("date:T", title=None), y=alt.Y("moyenne 20 j:Q", title="Sentiment (MM 20 j)")).properties(
        height=200, title="Sentiment journalier des titres r/worldnews (2008-2016)"), width="stretch")
    st.subheader("Comparaison Naive Bayes / Transformer (test)")
    st.dataframe(table("sentiment_comparison", index_col=0).round(3), width="stretch")


# ------------------------------------------------------------------ 4. Technique
elif page == PAGES[3]:
    st.title("📉 Agent Technique — réseau récurrent")
    art, _, _ = load_artifacts()
    st.markdown(f"Le réseau **{art.tech_cell.upper()}** (ensemble de 3 graines) lit les **30 derniers jours** de 14 indicateurs et estime la probabilité "
                "que le prix monte **le lendemain**.")
    c1, c2 = st.columns([1, 3])
    tick = c1.selectbox("Titre", C.TICKERS)
    per = c1.selectbox("Période", ["Test 2014-01 → 2016-06", "Test 2 2016-07 → 2020-03", "Validation 2013"])
    key = {"Test 2014-01 → 2016-06": "test", "Test 2 2016-07 → 2020-03": "test2", "Validation 2013": "val"}[per]
    pr = pd.read_parquet(C.DATA_PROC / "technical_predictions.parquet")[f"{art.tech_cell}_{key}"].dropna().rename("p_up").reset_index()
    pr = pr[pr.ticker == tick].merge(load_panel()[["date", "ticker", "y_up", "close"]], on=["date", "ticker"])
    pr["p_up (MM 20 j)"] = pr.p_up.rolling(20).mean()
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(pr.y_up, pr.p_up)
    kpi(c1, "AUC sur la période", num(auc, 3), "0,5 = hasard")
    c1.metric("Accuracy (seuil 0,5)", pct(((pr.p_up >= 0.5) == pr.y_up).mean()))
    c1.metric("Jours réellement haussiers", pct(pr.y_up.mean()))
    c2.altair_chart(alt.Chart(pr).mark_line(color="#00798C").encode(x=alt.X("date:T", title=None), y=alt.Y("p_up (MM 20 j):Q", scale=alt.Scale(zero=False), title="p_up")).properties(
        height=220, title=f"{tick} — probabilité de hausse estimée (moyenne mobile 20 j)"), width="stretch")
    c2.altair_chart(alt.Chart(pr).mark_line(color=COLORS[tick]).encode(x=alt.X("date:T", title=None), y=alt.Y("close:Q", scale=alt.Scale(zero=False), title="Prix ($)")).properties(
        height=180, title="Prix ajusté sur la même période"), width="stretch")
    st.info("Les variations de p_up ne précèdent pas celles du prix : hors échantillon, le réseau est au niveau du hasard (efficience des marchés).")
    st.subheader("Amélioration v3 — prévision de la volatilité des 10 prochains jours")
    a_, b_ = {"test": (C.TEST_START, C.TEST_END), "test2": (C.OOS2_START, C.OOS2_END), "val": (C.VAL_START, C.VAL_END)}[key]
    vf = vol_forecast_series(tick, a_, b_)
    if vf.empty:
        st.caption("Prévision de volatilité non disponible (non retenue sur la validation).")
    else:
        vm = vf.melt("date", var_name="série", value_name="volatilité").dropna()
        st.altair_chart(alt.Chart(vm).mark_line().encode(x=alt.X("date:T", title=None), y=alt.Y("volatilité:Q", axis=alt.Axis(format="%"), title="Volatilité annualisée"),
                        color=alt.Color("série:N", scale=alt.Scale(domain=["réalisée 10 j suivants", "prévue (LSTM/RNN)", "passée 20 j"], range=["#30343F", "#D1495B", "#2E5A88"]))).properties(
            height=240, title=f"{tick} — la volatilité, elle, est prévisible"), width="stretch")
        ok = vf.dropna()
        err_nn = np.sqrt(np.mean((np.log(ok["prévue (LSTM/RNN)"]) - np.log(ok["réalisée 10 j suivants"])) ** 2))
        err_p = np.sqrt(np.mean((np.log(ok["passée 20 j"]) - np.log(ok["réalisée 10 j suivants"])) ** 2))
        k = st.columns(2)
        kpi(k[0], "Erreur du réseau (RMSE log-vol)", num(err_nn, 3), "plus bas = mieux")
        kpi(k[1], "Erreur de la persistance vol_20", num(err_p, 3), "référence naïve")
        vc = T / "volatility_comparison.csv"
        if vc.exists():
            st.dataframe(pd.read_csv(vc, header=[0, 1], index_col=0).round(3), width="stretch")
    tc = pd.read_csv(T / "technical_comparison.csv", header=[0, 1], index_col=0)
    st.subheader("Comparaison des modèles (AUC)")
    st.dataframe(tc["AUC"].round(3), width="stretch")


# ------------------------------------------------------------------ 5. Risque
elif page == PAGES[4]:
    st.title("🛡️ Agent Risque — régression logistique")
    art, _, _ = load_artifacts()
    st.markdown("L'agent estime **p_risk** = probabilité d'une baisse de plus d'un écart-type sur les 5 prochains jours, puis fixe la **taille "
                "maximale** de la position : poids = 1/6 × min(1, 15 % / volatilité).")
    c1, c2 = st.columns([1, 2])
    tick = c1.selectbox("Titre", C.TICKERS, index=4)
    with c1:
        d = pick_date("Jour de bourse", "2020-03-16", key="riskdate")
    model = art.risk_nosent
    row = load_panel().query("ticker == @tick and date == @d")
    if row.empty:
        st.warning("Pas de données pour ce jour.")
    else:
        x = row[model.features].values[0].astype(float)
        if np.isnan(x).any():
            st.warning("Historique insuffisant pour ce titre à cette date.")
        else:
            p = float(model.predict_proba(x.reshape(1, -1))[0])
            q = art.params["risk_levels"]
            level = "élevé" if p >= q[1] else ("modéré" if p >= q[0] else "faible")
            vol20 = float(row.vol_20.iloc[0])
            vf = vol_forecast_series(tick, d, d) if art.params.get("use_vol_forecast") else pd.DataFrame()
            vol = float(vf["prévue (LSTM/RNN)"].iloc[0]) if not vf.empty else vol20
            src_vol = "prévue par le LSTM/RNN (10 j)" if not vf.empty else "passée 20 j"
            cap = C.MAX_WEIGHT * min(1.0, C.TARGET_VOL / vol)
            kpi(c1, "p_risk", pct(p), f"niveau {level}")
            kpi(c1, "Volatilité utilisée (annualisée)", pct(vol), f"{src_vol} — passée 20 j : {pct(vol20)}")
            kpi(c1, "Poids maximal autorisé", pct(cap), f"au lieu de {pct(C.MAX_WEIGHT)}")
            ex = pd.DataFrame(model.explain(x), columns=["variable", "contribution"]).head(8)
            c2.altair_chart(alt.Chart(ex).mark_bar().encode(x=alt.X("contribution:Q", title="Contribution au logit (+ = plus de risque)"),
                            y=alt.Y("variable:N", sort=None, title=None), color=alt.condition("datum.contribution > 0", alt.value("#D1495B"), alt.value("#66A182"))).properties(
                height=280, title="Pourquoi ? Les 8 variables qui pèsent le plus aujourd'hui"), width="stretch")
    st.subheader("Performances de détection")
    st.dataframe(table("risk_metrics").round(3), width="stretch", hide_index=True)
    st.subheader("Coefficients (variables standardisées)")
    st.dataframe(table("risk_coefficients", index_col=0).round(3), width="stretch")


# ------------------------------------------------------------------ 6. Simulation
elif page == PAGES[5]:
    st.title("🤖 Simulation du swarm — une journée")
    art, _, _ = load_artifacts()
    st.markdown("Le swarm est simulé depuis le début du mois jusqu'au jour choisi. On affiche **tous les messages** échangés ce jour-là "
                "pour le titre choisi, puis les décisions de l'agent de décision pour les 6 titres.")
    c = st.columns(3)
    with c[0]:
        d = pick_date("Jour à analyser", "2015-08-24", key="simdate")
    with c[1]:
        tick = st.selectbox("Titre suivi", C.TICKERS)
    with c[2]:
        st.caption("Exemples : 24/08/2015 (lundi noir chinois), 24/06/2016 (Brexit), 16/03/2020 (COVID)")
    if st.button("▶️ Lancer la simulation", type="primary"):
        params = dict(art.params[SW])
        with st.spinner("Les agents échangent leurs messages…"):
            start = d.replace(day=1) - pd.Timedelta(days=10)
            sw, hist = run_swarm(SW, start, d, params, record_date=d, record_ticker=tick)
        st.subheader("1. Qui écoute quoi (topologie du bus)")
        st.dataframe(pd.DataFrame([{"Sujet": k, "Agents abonnés": ", ".join(v)} for k, v in sw.bus.topology().items()]), hide_index=True, width="stretch")
        st.subheader(f"2. Messages du {d.date()} (ordre de traitement)")
        rows = []
        for m in sw.bus.log:
            pl = dict(m.payload)
            if m.topic == "market.snapshot":
                f = pl["features"]; pl = {"close": round(float(f["close"]), 2), "ret_1": round(float(f["ret_1"]), 4), "vol_20": round(float(f["vol_20"]), 3), "rsi_14": round(float(f["rsi_14"]), 3)}
            elif m.topic == "portfolio.state":
                pl = {"valeur": round(float(pl["equity"])), "drawdown": round(float(pl["drawdown"]), 4), "positions": len(pl["weights"])}
            elif m.topic == "news.sentiment":
                pl = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in pl.items() if k in ("available", "n_headlines", "sent_mean", "sent_z")}
            elif m.topic == "decision.order":
                pl = {"action": pl["action"], "cible": pl["target"], "score": None if pl["score"] is None or np.isnan(pl["score"]) else round(pl["score"], 3)}
            else:
                pl = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in pl.items() if k not in ("top_factors",)}
            rows.append({"#": m.msg_id, "Émetteur": m.sender, "Sujet": m.topic, "Contenu": str(pl)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        dec = pd.DataFrame([x for x in sw.decision.decisions if x["date"] == d])
        mine = dec[dec.ticker == tick].iloc[0]
        color = {"BUY": "green", "SELL": "red", "HOLD": "gray"}[mine.action]
        st.subheader(f"3. Décision pour {tick} : :{color}[**{mine.action}**]")
        st.code(mine.why.replace(", p_risk", ",\np_risk"), language=None, wrap_lines=True)
        st.subheader("4. Décisions du jour pour les 6 titres")
        show = dec[["ticker", "action", "target", "score", "p_up", "p_risk"]].rename(columns={"target": "poids cible"})
        st.dataframe(show.round(4), hide_index=True, width="stretch")
        h = hist.loc[d]
        k = st.columns(3)
        k[0].metric("Valeur du portefeuille", f"{h.equity:,.0f} $".replace(",", " "))
        k[1].metric("Exposition investie", pct(h.exposure))
        k[2].metric("Drawdown", pct(h.drawdown, 2))
    else:
        st.image(str(F / "arch_02_sequence.png"), caption="Ce qui va se passer : 8 types de messages par jour", width="stretch")


# ------------------------------------------------------------------ 7. Backtest
elif page == PAGES[6]:
    st.title("🧪 Backtest interactif")
    art, _, _ = load_artifacts()
    st.markdown("Rejouez une stratégie jour par jour (capital 100 000 $, frais 10 pb) et comparez-la au **Buy & Hold**. "
                "Les paramètres par défaut sont ceux **calibrés sur 2013** ; modifiez-les pour voir leur effet.")
    c1, c2 = st.columns([1, 3])
    var = c1.selectbox("Stratégie", [SW, OV, TR, TSE, TS])
    per = c1.selectbox("Période", list(PERIODS), index=1)
    base = dict(art.params.get(var, {}))
    params = {}
    if var != OV:
        params["theta"] = c1.slider("θ — seuil du score pour acheter", 0.0, 3.0, float(base.get("theta", 1.0)), 0.25)
    if var in (TSE, SW):
        params["w_sent"] = c1.slider("w_s — poids du sentiment", 0.0, 2.0, float(base.get("w_sent", 0.0)), 0.25)
    if var in (TR, OV, SW):
        t0 = float(base.get("tau", 1.01))
        veto = c1.checkbox("Activer le veto du risque", value=t0 < 1)
        params["tau"] = c1.slider("τ — seuil de veto (p_risk)", 0.10, 0.30, min(t0, 0.30) if t0 < 1 else 0.20, 0.01) if veto else 1.01
    if var != OV:
        params["min_hold"] = c1.select_slider("Durée minimale de détention (jours)", C.MIN_HOLD_GRID, value=int(base.get("min_hold", 1)))
    params["use_vol_forecast"] = c1.checkbox("Taille selon la volatilité PRÉVUE (LSTM/RNN)", value=bool(art.params.get("use_vol_forecast", False)))
    if var == SW:
        params["theta_nonews"] = base.get("theta_nonews", params.get("theta"))
        params["tau_nonews"] = base.get("tau_nonews", params["tau"]) if params["tau"] == base.get("tau", 1.01) else params["tau"]
    if c1.button("▶️ Lancer le backtest", type="primary"):
        a, b = PERIODS[per]
        with st.spinner("Simulation jour par jour… (≈ 10 à 60 s la première fois)"):
            sw, h = run_swarm(var, a, b, params)
            swb, hb = run_swarm(BH, a, b, {})
        m, mb = sw.summary(h), swb.summary(hb)
        keys = ["Rendement total", "CAGR", "Volatilité ann.", "Sharpe", "Max Drawdown", "Exposition moy.", "Nb transactions"]
        fmt = lambda k, v: num(v) if k == "Sharpe" else (str(int(v)) if k == "Nb transactions" else pct(v))
        c2.dataframe(pd.DataFrame({var: [fmt(k, m[k]) for k in keys], BH: [fmt(k, mb[k]) for k in keys]}, index=keys), width="stretch")
        eq = pd.concat([h.equity.rename(var), hb.equity.rename(BH)], axis=1).reset_index().melt("date", var_name="stratégie", value_name="valeur")
        dd = pd.concat([h.drawdown.rename(var), hb.drawdown.rename(BH)], axis=1).reset_index().melt("date", var_name="stratégie", value_name="drawdown")
        sc = alt.Scale(domain=[var, BH], range=["#8D6A9F", "#2E5A88"])
        c2.altair_chart(alt.Chart(eq).mark_line().encode(x=alt.X("date:T", title=None), y=alt.Y("valeur:Q", title="Valeur ($)", scale=alt.Scale(zero=False)),
                        color=alt.Color("stratégie:N", scale=sc)).properties(height=260, title="Valeur du portefeuille"), width="stretch")
        c2.altair_chart(alt.Chart(dd).mark_line().encode(x=alt.X("date:T", title=None), y=alt.Y("drawdown:Q", title="Drawdown", axis=alt.Axis(format="%")),
                        color=alt.Color("stratégie:N", scale=sc)).properties(height=180, title="Drawdown (perte depuis le plus haut)"), width="stretch")
        c2.altair_chart(alt.Chart(h.reset_index()).mark_area(color="#8D6A9F", opacity=0.5).encode(x=alt.X("date:T", title=None), y=alt.Y("exposure:Q", title="Exposition", axis=alt.Axis(format="%"))).properties(
            height=140, title=f"Part du capital investie — {var}"), width="stretch")
        if per.startswith("Validation"):
            st.caption("Validation 2013 : c'est sur cette période que les paramètres ont été choisis (résultat optimiste par construction).")
        elif {k: v for k, v in params.items() if k in ("theta", "w_sent", "tau", "min_hold")} != {k: base.get(k, 1 if k == "min_hold" else None) for k in params if k in ("theta", "w_sent", "tau", "min_hold")}:
            st.warning("Paramètres modifiés à la main après avoir vu cette période : ce résultat n'est pas une évaluation honnête "
                       "(sur-optimisation). Les résultats officiels utilisent les paramètres calibrés sur 2013.")
    else:
        c2.info("Choisissez une stratégie et une période, puis cliquez sur « Lancer le backtest ».")
        c2.image(str(F / "bt_01_equity_test2.png"), width="stretch")


# ------------------------------------------------------------------ 8. Résultats
else:
    st.title("📁 Résultats du pipeline")
    tab1, tab2 = st.tabs(["Tableaux de backtest", "Graphiques"])
    with tab1:
        cols = ["Rendement total", "CAGR", "Sharpe", "Sharpe IC95 bas", "Sharpe IC95 haut", "Max Drawdown", "Calmar", "Exposition moy.", "Nb transactions"]
        for tag, nom in [("backtest_test", "Test 2014-01 → 2016-06 (avec news)"), ("backtest_test2", "Test 2 2016-07 → 2020-03 (sans news, COVID)")]:
            st.subheader(nom)
            st.dataframe(table(tag, index_col=0)[cols].round(3), width="stretch")
        st.caption("Les intervalles de confiance du Sharpe (bootstrap par blocs) se chevauchent : aucune différence de Sharpe n'est statistiquement établie.")
    with tab2:
        figs = sorted(p.name for p in F.glob("*.png"))
        groups = {"Architecture": "arch", "Données (EDA)": "eda", "Sentiment": "sent", "Technique": "tech", "Risque": "risk", "Backtest": "bt"}
        g = st.radio("Thème", list(groups), horizontal=True)
        for f in [x for x in figs if x.startswith(groups[g])]:
            st.image(str(F / f), caption=f, width="stretch")

"""
Étape 1 — Préparation des données et analyse exploratoire (EDA).

Entrées  : data/raw/** (CSV Jackson Crow + corpus de news)
Sorties  : data/processed/panel.parquet  (features + labels pour tous les tickers)
           results/tables/eda_*.csv, results/figures/eda_*.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import adfuller, acf

from src import config as C
from src.data.loader import load_universe, load_labelled_news, load_dated_headlines
from src.data.features import build_panel
from src.utils import setup_plots, savefig, save_table, save_json, Logger

log = Logger("s01_prepare_eda")
setup_plots()
summary = {}

# ---------------------------------------------------------------- 1. Prix
prices = load_universe()
rows = []
for t, df in prices.items():
    rows.append({"Ticker": t, "Première date": df.index.min().date(), "Dernière date": df.index.max().date(),
                 "Lignes brutes": df.attrs["n_raw"], "Lignes retirées": df.attrs["n_removed"], "Lignes finales": len(df),
                 "Prix min": round(df.close.min(), 4), "Prix max": round(df.close.max(), 2)})
cov = pd.DataFrame(rows).set_index("Ticker")
save_table(cov, "eda_price_coverage")
log("Couverture des prix :\n", cov.to_string())

# statistiques des rendements journaliers sur la période d'étude 2005-2020
start = pd.Timestamp(C.LSTM_TRAIN_START)
rets = pd.DataFrame({t: np.log(df.close).diff() for t, df in prices.items()}).loc[start:].dropna()
st = []
for t in rets:
    r = rets[t]
    jb = stats.jarque_bera(r)
    adf_p = adfuller(np.log(prices[t].close.loc[start:]), autolag="AIC")[1]
    adf_r = adfuller(r, autolag="AIC")[1]
    st.append({"Ticker": t, "Moyenne (%/j)": r.mean() * 100, "Écart-type (%/j)": r.std() * 100,
               "Vol. ann. (%)": r.std() * np.sqrt(252) * 100, "Asymétrie": stats.skew(r), "Kurtosis (excès)": stats.kurtosis(r),
               "Min (%)": r.min() * 100, "Max (%)": r.max() * 100, "Jarque-Bera p": jb.pvalue,
               "ADF p (log-prix)": adf_p, "ADF p (rendements)": adf_r, "ACF lag1": acf(r, nlags=1)[1]})
stat_tab = pd.DataFrame(st).set_index("Ticker").round(4)
save_table(stat_tab, "eda_return_stats")
log("Statistiques des rendements :\n", stat_tab.to_string())

# Fig 1 : prix normalisés (base 100) 2005-2020 en échelle log
fig, ax = plt.subplots(figsize=(11, 5))
for t, df in prices.items():
    s = df.close.loc[start:]
    ax.plot(s / s.iloc[0] * 100, label=t, lw=1.4 if t != C.BENCHMARK else 2.5, ls="-" if t != C.BENCHMARK else "--")
for a, b, lab, col in [(C.LSTM_TRAIN_START, C.TRAIN_END, "Entraînement", "#2E5A88"), (C.VAL_START, C.VAL_END, "Validation", "#EDAE49"),
                       (C.TEST_START, C.TEST_END, "Test", "#D1495B"), (C.OOS2_START, C.OOS2_END, "Test 2 (sans news)", "#8D6A9F")]:
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=col, alpha=0.08, label=lab)
ax.set_yscale("log"); ax.set_title("Prix ajustés normalisés (base 100 au 03/01/2005, échelle log) et découpage chronologique")
ax.set_ylabel("Indice (log)"); ax.legend(ncol=4, fontsize=8, loc="upper left")
savefig(fig, "eda_01_prices")

# Fig 2 : distribution des rendements vs loi normale
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
r = rets["AAPL"]
sns.histplot(r, bins=120, stat="density", ax=axes[0], color="#2E5A88")
x = np.linspace(r.min(), r.max(), 300)
axes[0].plot(x, stats.norm.pdf(x, r.mean(), r.std()), color="#D1495B", lw=2, label="Loi normale ajustée")
axes[0].set_title("AAPL — distribution des rendements journaliers"); axes[0].legend(); axes[0].set_xlim(-0.12, 0.12)
stats.probplot(r, dist="norm", plot=axes[1]); axes[1].set_title("AAPL — QQ-plot vs normale")
savefig(fig, "eda_02_returns_dist")

# Fig 3 : corrélation des rendements
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(rets.corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
ax.set_title("Corrélation des rendements journaliers (2005-2020)")
savefig(fig, "eda_03_corr")

# Fig 4 : volatilité glissante 60 j
fig, ax = plt.subplots(figsize=(11, 4))
(rets.rolling(60).std() * np.sqrt(252)).plot(ax=ax, lw=1)
ax.set_title("Volatilité annualisée glissante (60 jours) — regroupement de volatilité"); ax.set_ylabel("Volatilité")
savefig(fig, "eda_04_rolling_vol")

# Fig 5 : autocorrélation des rendements et des rendements au carré (QQQ)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
q = rets[C.BENCHMARK]
lags = np.arange(1, 31)
for ax, series, title in [(axes[0], q, "ACF des rendements (QQQ)"), (axes[1], q ** 2, "ACF des rendements² (QQQ)")]:
    a = acf(series, nlags=30)[1:]
    ax.bar(lags, a, color="#2E5A88"); ax.axhline(1.96 / np.sqrt(len(series)), color="#D1495B", ls="--"); ax.axhline(-1.96 / np.sqrt(len(series)), color="#D1495B", ls="--")
    ax.set_title(title); ax.set_xlabel("Décalage (jours)")
savefig(fig, "eda_05_acf")

# ---------------------------------------------------------------- 2. Panel de features
panel = build_panel(prices)
panel.to_parquet(C.DATA_PROC / "panel.parquet")
log("Panel :", panel.shape, panel.date.min().date(), "->", panel.date.max().date())
split_rows = []
for name, a, b in [("Entraînement LSTM", C.LSTM_TRAIN_START, C.TRAIN_END), ("Validation", C.VAL_START, C.VAL_END),
                   ("Test", C.TEST_START, C.TEST_END), ("Test 2 (sans news)", C.OOS2_START, C.OOS2_END)]:
    m = (panel.date >= a) & (panel.date <= b)
    split_rows.append({"Bloc": name, "Début": a, "Fin": b, "Observations": int(m.sum()),
                       "Jours de bourse": panel.loc[m, "date"].nunique(),
                       "% jours haussiers (y_up)": panel.loc[m, "y_up"].mean() * 100,
                       "% évènements de risque (y_risk)": panel.loc[m, "y_risk"].mean() * 100})
splits = pd.DataFrame(split_rows).set_index("Bloc").round(2)
save_table(splits, "eda_splits")
log("Découpage :\n", splits.to_string())

# Fig 6 : corrélation entre features (train)
mtr = (panel.date >= C.LSTM_TRAIN_START) & (panel.date <= C.TRAIN_END)
feats = sorted(set(C.TECH_FEATURES) | set(f for f in C.RISK_FEATURES if not f.startswith("sent")))
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(panel.loc[mtr, feats].corr(), cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, annot=True, fmt=".1f", annot_kws={"size": 6})
ax.set_title("Corrélation entre indicateurs techniques (période d'entraînement)")
savefig(fig, "eda_06_feature_corr")

# Pouvoir prédictif brut : corrélation de Spearman feature(t) vs rendement(t+1) sur le train
ic = {f: stats.spearmanr(panel.loc[mtr, f], panel.loc[mtr, "fwd_ret_1"], nan_policy="omit")[0] for f in feats}
ic = pd.Series(ic, name="IC Spearman (train)").sort_values()
save_table(ic.to_frame().round(4), "eda_feature_ic")
fig, ax = plt.subplots(figsize=(7, 5))
ic.plot.barh(ax=ax, color=["#D1495B" if v < 0 else "#2E5A88" for v in ic])
ax.set_title("Corrélation de rang feature(t) ↔ rendement(t+1) (train)"); ax.set_xlabel("IC de Spearman")
savefig(fig, "eda_07_feature_ic")

# ---------------------------------------------------------------- 3. News annotées
news = load_labelled_news()
summary["news_raw"], summary["news_dupes"], summary["news_final"] = news.attrs["n_raw"], news.attrs["n_dupes"], len(news)
news["n_words"] = news.text.str.split().str.len()
cls = news.label.value_counts().rename("Effectif").to_frame()
cls["%"] = (cls["Effectif"] / len(news) * 100).round(2)
save_table(cls, "eda_news_classes")
log("Corpus annoté : brut", news.attrs["n_raw"], "doublons", news.attrs["n_dupes"], "final", len(news), "\n", cls.to_string())
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
order = ["negative", "neutral", "positive"]
sns.countplot(data=news, x="label", order=order, ax=axes[0], palette=["#D1495B", "#7f8c8d", "#66A182"], hue="label", legend=False)
axes[0].set_title("Répartition des classes de sentiment")
sns.boxplot(data=news, x="label", y="n_words", order=order, ax=axes[1], palette=["#D1495B", "#7f8c8d", "#66A182"], hue="label", legend=False)
axes[1].set_title("Longueur des phrases (mots) par classe")
savefig(fig, "eda_08_news_classes")
summary["news_len_mean"] = float(news.n_words.mean())

# ---------------------------------------------------------------- 4. Titres datés
hd = load_dated_headlines()
per_day = hd.groupby("date").size()
summary.update({"headlines_total": len(hd), "headline_days": int(per_day.size), "headlines_first": str(hd.date.min().date()),
                "headlines_last": str(hd.date.max().date()), "headlines_per_day_median": float(per_day.median())})
log("Titres datés :", summary)
save_json(summary, C.TAB_DIR / "eda_summary.json")
log("EDA terminée.")

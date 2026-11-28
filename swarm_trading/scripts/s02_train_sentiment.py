"""
Étape 2 — Agent de sentiment : Naive Bayes vs Transformer léger.

Le corpus FinancialPhraseBank n'est PAS une série temporelle (phrases sans date) :
un découpage stratifié aléatoire est donc légitime ici. Les doublons ont été retirés
avant le découpage pour éviter qu'une même phrase soit à la fois en train et en test.

Découpage : 80 % train (dont 10 % de validation interne) / 20 % test.
Sélection du modèle utilisé par l'agent : meilleur F1-macro sur la VALIDATION.
Ensuite : calcul du sentiment journalier sur les titres datés (même code que l'agent).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, cohen_kappa_score
from sklearn.model_selection import train_test_split

from src import config as C
from src.agents.base import MessageBus
from src.agents.sentiment_agent import NewsSentimentAgent
from src.data.loader import load_labelled_news, load_dated_headlines
from src.models.sentiment import NaiveBayesSentiment, TransformerSentiment, LABELS, LABEL2ID
from src.utils import setup_plots, savefig, save_table, save_json, Logger, set_seed

log = Logger("s02_train_sentiment")
setup_plots(); set_seed(42)

news = load_labelled_news()
y = news.label.map(LABEL2ID).values
X_trf, X_te, y_trf, y_te = train_test_split(news.text.to_numpy(dtype=object), y, test_size=C.SENT_TEST_SIZE, stratify=y, random_state=42)
X_tr, X_va, y_tr, y_va = train_test_split(X_trf, y_trf, test_size=0.1, stratify=y_trf, random_state=42)
log(f"train={len(X_tr)} val={len(X_va)} test={len(X_te)}")

def evaluate(name, model, X, yt):
    P = model.predict_proba(X); yp = P.argmax(1)
    return {"Modèle": name, "Accuracy": accuracy_score(yt, yp), "F1 macro": f1_score(yt, yp, average="macro"),
            "F1 pondéré": f1_score(yt, yp, average="weighted"), "Kappa de Cohen": cohen_kappa_score(yt, yp),
            **{f"F1 {l}": v for l, v in zip(LABELS, f1_score(yt, yp, average=None))}}, yp

# ---- Baseline : classe majoritaire
maj = np.bincount(y_tr).argmax()
base = {"Modèle": "Classe majoritaire", "Accuracy": accuracy_score(y_te, np.full_like(y_te, maj)),
        "F1 macro": f1_score(y_te, np.full_like(y_te, maj), average="macro")}

# ---- Naive Bayes
t0 = time.time()
nb = NaiveBayesSentiment().fit(X_tr, y_tr)
nb_time = time.time() - t0
log("NB meilleurs hyperparamètres :", nb.best_params_, "CV F1 =", round(nb.cv_score_, 4), f"({nb_time:.1f}s)")
nb_val = f1_score(y_va, nb.predict(X_va), average="macro")

# ---- Transformer
t0 = time.time()
tr = TransformerSentiment(C.TRANSFORMER, seed=42).fit(X_tr, y_tr, X_va, y_va)
tr_time = time.time() - t0
log("Transformer meilleur F1 val =", round(tr.best_val_f1_, 4), f"({tr_time:.1f}s, {len(tr.history)} époques)")
n_params = sum(p.numel() for p in tr.model.parameters())

res_nb, yp_nb = evaluate("Naive Bayes (TF-IDF)", nb, X_te, y_te)
res_tr, yp_tr = evaluate("Transformer léger", tr, X_te, y_te)
res_nb.update({"F1 macro validation": nb_val, "Temps entraînement (s)": nb_time, "Paramètres": len(nb.pipe.named_steps['tfidf'].vocabulary_) * 3})
res_tr.update({"F1 macro validation": tr.best_val_f1_, "Temps entraînement (s)": tr_time, "Paramètres": n_params})
tab = pd.DataFrame([base, res_nb, res_tr]).set_index("Modèle")
save_table(tab.round(4), "sentiment_comparison")
log("\n", tab.round(4).to_string())

# Test de McNemar (les deux modèles se trompent-ils sur les mêmes exemples ?)
a = (yp_nb == y_te); b = (yp_tr == y_te)
n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
mcnemar_p = stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
log(f"McNemar : NB juste/Transformer faux={n01}, NB faux/Transformer juste={n10}, p={mcnemar_p:.4f}")

for name, yp in [("nb", yp_nb), ("transformer", yp_tr)]:
    rep = pd.DataFrame(classification_report(y_te, yp, target_names=LABELS, output_dict=True)).T.round(4)
    save_table(rep, f"sentiment_report_{name}")

selected = "transformer" if tr.best_val_f1_ > nb_val else "nb"
log("Modèle retenu pour l'agent (critère : F1 macro validation) :", selected)
joblib.dump(nb, C.MODELS_DIR / "sentiment_nb.joblib")
tr.save(C.MODELS_DIR / "sentiment_transformer.pt")
save_json({"selected": selected, "val_f1_nb": nb_val, "val_f1_transformer": tr.best_val_f1_,
           "nb_params": nb.best_params_, "transformer_cfg": C.TRANSFORMER, "transformer_params": n_params,
           "mcnemar": {"nb_only_correct": n01, "tr_only_correct": n10, "p_value": mcnemar_p},
           "top_words_nb": nb.top_words(12)}, C.MODELS_DIR / "sentiment_selected.json")

# ---- Figures
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, yp, title in [(axes[0], yp_nb, "Naive Bayes"), (axes[1], yp_tr, "Transformer léger")]:
    cm = confusion_matrix(y_te, yp, normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS, ax=ax, vmin=0, vmax=1)
    ax.set_title(f"{title} — matrice de confusion (test, normalisée)"); ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
savefig(fig, "sent_01_confusion")

h = pd.DataFrame(tr.history)
fig, ax = plt.subplots(figsize=(8, 3.8)); ax2 = ax.twinx()
ax.plot(h.epoch, h.train_loss, color="#2E5A88", marker="o", ms=3, label="Perte entraînement")
ax2.plot(h.epoch, h.val_f1_macro, color="#D1495B", marker="s", ms=3, label="F1 macro validation")
ax.set_xlabel("Époque"); ax.set_ylabel("Perte (entropie croisée)"); ax2.set_ylabel("F1 macro")
ax.set_title("Transformer léger — courbes d'apprentissage"); fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0))
savefig(fig, "sent_02_transformer_curve")
save_table(h, "sentiment_transformer_history", index=False)

# ---- Sentiment journalier sur titres datés (code identique à celui de l'agent)
model = tr if selected == "transformer" else nb
panel = pd.read_parquet(C.DATA_PROC / "panel.parquet")
days = pd.DatetimeIndex(sorted(panel.date.unique()))
hd = load_dated_headlines()
agent = NewsSentimentAgent(MessageBus(), model, hd, days, selected)
t0 = time.time()
daily = agent.precompute(days[(days >= pd.Timestamp(C.NEWS_START)) & (days <= pd.Timestamp("2016-07-05"))])
log(f"Sentiment journalier calculé sur {daily.available.sum()} jours en {time.time()-t0:.1f}s")
daily.to_parquet(C.DATA_PROC / "daily_sentiment.parquet")

# Exemples de classification de titres (pour le rapport)
sample = hd[hd.date == "2015-08-24"].headline.head(8).tolist()
P = model.predict_proba(sample)
ex = pd.DataFrame({"Titre": sample, "P(neg)": P[:, 0], "P(neu)": P[:, 1], "P(pos)": P[:, 2], "Classe": [LABELS[i] for i in P.argmax(1)]}).round(3)
save_table(ex, "sentiment_examples_2015-08-24", index=False)
# distribution des classes prédites sur les titres Reddit (glissement de domaine)
allP = model.predict_proba(hd.headline.tolist())
dist = pd.Series(allP.argmax(1)).map(dict(enumerate(LABELS))).value_counts(normalize=True).rename("Part prédite").to_frame()
dist["Part dans FinancialPhraseBank"] = news.label.value_counts(normalize=True)
save_table(dist.round(4), "sentiment_domain_shift")
log("Répartition des classes prédites sur titres Reddit :\n", dist.round(3).to_string())

# Analyse : le sentiment journalier est-il lié aux rendements futurs ? (période d'entraînement uniquement + test)
q = panel[panel.ticker == "AAPL"].set_index("date")
qqq = pd.read_parquet(C.DATA_PROC / "panel.parquet")
bench = np.log(pd.read_csv(C.ETF_DIR / "QQQ.csv", parse_dates=["Date"]).set_index("Date")["Adj Close"])
fwd = (bench.shift(-1) - bench).rename("qqq_fwd_1")
dd = daily.set_index("date").join(fwd)
dd = dd[dd.available]
rows = []
for nm, a, b in [("Entraînement (2008-08→2012)", C.NEWS_START, C.TRAIN_END), ("Validation 2013", C.VAL_START, C.VAL_END), ("Test (2014→2016-06)", C.TEST_START, C.TEST_END)]:
    s = dd.loc[a:b]
    for f in ["sent_mean", "sent_z", "sent_neg_share"]:
        rho, p = stats.spearmanr(s[f], s["qqq_fwd_1"], nan_policy="omit")
        rows.append({"Période": nm, "Feature": f, "Spearman ρ": rho, "p-value": p, "n": len(s)})
link = pd.DataFrame(rows).round(4)
save_table(link, "sentiment_vs_returns", index=False)
log("Lien sentiment(t) ↔ rendement QQQ(t+1) :\n", link.to_string())

fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
s = dd["sent_mean"]
axes[0].plot(s.index, s, color="#B0B7C3", lw=0.6, label="Quotidien")
axes[0].plot(s.index, s.rolling(20).mean(), color="#D1495B", lw=1.8, label="Moyenne mobile 20 j")
axes[0].set_title("Sentiment moyen des titres (P(pos) − P(neg)), modèle retenu"); axes[0].legend(fontsize=8)
qc = np.exp(bench.loc[s.index.min():s.index.max()])
axes[1].plot(qc.index, qc, color="#2E5A88"); axes[1].set_title("QQQ (prix ajusté)")
savefig(fig, "sent_03_daily_sentiment")
log("Étape 2 terminée.")

"""
Étape 4 — Agent de risque : régression logistique (avec / sans features de sentiment).

Cible : y_risk(t) = 1 si rendement(t→t+5) < −1 σ (vol 20 j ramenée à 5 j).
Entraînement : 2008-08-08 → 2012-12-31 (période où les news existent), embargo de 10 jours.
Validation (choix de C) : 2013. Test : 2014-01 → 2016-06. Test 2 (modèle sans news) : 2016-07 → 2020-03.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve, precision_score, recall_score, average_precision_score
from sklearn.calibration import calibration_curve

from src import config as C
from src.data.features import split_mask, train_mask_with_embargo
from src.models.risk import RiskFilter
from src.utils import setup_plots, savefig, save_table, save_json, Logger

log = Logger("s04_train_risk")
setup_plots()

panel = pd.read_parquet(C.DATA_PROC / "panel.parquet")
sent = pd.read_parquet(C.DATA_PROC / "daily_sentiment.parquet")[["date", "available", "sent_mean", "sent_z", "sent_neg_share"]]
df = panel.merge(sent, on="date", how="left")
df["available"] = df["available"].fillna(False).astype(bool)
df.to_parquet(C.DATA_PROC / "panel_with_sentiment.parquet")

FEAT_S = C.RISK_FEATURES
FEAT_N = [f for f in C.RISK_FEATURES if not f.startswith("sent")]
blocks = {"train": train_mask_with_embargo(df, C.NEWS_START, C.TRAIN_END), "val": split_mask(df.date, C.VAL_START, C.VAL_END),
          "test": split_mask(df.date, C.TEST_START, C.TEST_END), "test2": split_mask(df.date, C.OOS2_START, C.OOS2_END)}

def get(block, feats):
    d = df[blocks[block]].dropna(subset=feats + ["y_risk"])
    return d, d[feats].values, d["y_risk"].values

models, rows, curves = {}, [], {}
for name, feats in [("sent", FEAT_S), ("nosent", FEAT_N)]:
    _, Xtr, ytr = get("train", feats); dva, Xva, yva = get("val", feats)
    m = RiskFilter(feats).fit(Xtr, ytr, Xva, yva)
    models[name] = m
    joblib.dump(m, C.MODELS_DIR / f"risk_logreg_{name}.joblib")
    log(f"[{name}] n_train={len(ytr)} taux d'évènements={ytr.mean():.3f} — recherche de C :", m.search_, "=> C =", m.C_)
    for b in ["train", "val", "test", "test2"]:
        if name == "sent" and b == "test2":
            continue   # pas de news après juillet 2016
        d, X, y = get(b, feats)
        p = m.predict_proba(X)
        rows.append({"Modèle": "LogReg + sentiment" if name == "sent" else "LogReg sans sentiment", "Bloc": b, "n": len(y),
                     "Taux évènements": y.mean(), "AUC": roc_auc_score(y, p), "Average precision": average_precision_score(y, p),
                     "Brier": brier_score_loss(y, p), "Brier (taux constant)": brier_score_loss(y, np.full(len(y), ytr.mean()))})
        curves[(name, b)] = (y, p, d)

# baseline simple : la volatilité seule (règle « vol élevée = risque élevé »)
for b in ["val", "test", "test2"]:
    d, X, y = get(b, FEAT_N)
    rows.append({"Modèle": "Baseline : vol_20 seule", "Bloc": b, "n": len(y), "Taux évènements": y.mean(),
                 "AUC": roc_auc_score(y, d["vol_20"]), "Average precision": average_precision_score(y, d["vol_20"])})
res = pd.DataFrame(rows)
save_table(res.round(4), "risk_metrics", index=False)
log("\n", res.round(4).to_string())

# Coefficients (interprétation)
coef = pd.DataFrame({n: pd.Series(models[n].coefficients()[0]) for n in models}).rename(columns={"sent": "Avec sentiment", "nosent": "Sans sentiment"})
coef = coef.reindex(FEAT_S)
save_table(coef.round(4), "risk_coefficients")
log("Coefficients (variables standardisées) :\n", coef.round(4).to_string())
odds = np.exp(coef["Avec sentiment"]).rename("Odds ratio (+1 σ)")
save_table(odds.round(4).to_frame(), "risk_odds_ratios")

# Seuils candidats τ (quantiles de p_risk sur la validation) — le choix final est fait en s05 (Sharpe validation)
SEL_R = "sent" if models["sent"].val_auc_ > models["nosent"].val_auc_ else "nosent"
yv, pv, _ = curves[(SEL_R, "val")]
thr = []
for q in [0.70, 0.80, 0.90, 0.95]:
    tau = float(np.quantile(pv, q))
    for b in ["val", "test"]:
        y, p, _ = curves[(SEL_R, b)]
        thr.append({"Quantile (val)": q, "τ": tau, "Bloc": b, "% jours en veto": (p >= tau).mean(),
                    "Précision": precision_score(y, p >= tau, zero_division=0), "Rappel": recall_score(y, p >= tau),
                    "Lift": precision_score(y, p >= tau, zero_division=0) / y.mean()})
thr = pd.DataFrame(thr)
save_table(thr.round(4), "risk_thresholds", index=False)
log("Seuils :\n", thr.round(4).to_string())
use_sent = bool(models["sent"].val_auc_ > models["nosent"].val_auc_)
log(f"AUC validation : avec sentiment={models['sent'].val_auc_:.4f}, sans={models['nosent'].val_auc_:.4f} => sentiment utilisé par l'agent de risque : {use_sent}")
save_json({"tau_candidates": sorted(set(thr["τ"].round(6))), "C_sent": models["sent"].C_, "C_nosent": models["nosent"].C_,
           "use_sent_in_risk": use_sent, "val_auc_sent": models["sent"].val_auc_, "val_auc_nosent": models["nosent"].val_auc_,
           "features_sent": FEAT_S, "features_nosent": FEAT_N}, C.MODELS_DIR / "risk_meta.json")

# Test : le sentiment améliore-t-il l'AUC ? (bootstrap apparié sur le test)
_, Xs, ys = get("test", FEAT_S); dts = get("test", FEAT_S)[0]
pn = models["nosent"].predict_proba(dts[FEAT_N].values); ps = models["sent"].predict_proba(Xs)
rng = np.random.default_rng(0); diffs = []
for _ in range(1000):
    i = rng.integers(0, len(ys), len(ys))
    if ys[i].min() == ys[i].max():
        continue
    diffs.append(roc_auc_score(ys[i], ps[i]) - roc_auc_score(ys[i], pn[i]))
diffs = np.array(diffs)
boot = {"delta_auc": float(roc_auc_score(ys, ps) - roc_auc_score(ys, pn)), "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]}
save_json(boot, C.TAB_DIR / "risk_sentiment_bootstrap.json")
log("Apport du sentiment sur le test (ΔAUC, IC 95 % bootstrap) :", boot)

# ---- Figures
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for name, b, lab in [("sent", "test", "Avec sentiment — test"), ("nosent", "test", "Sans sentiment — test"), ("nosent", "test2", "Sans sentiment — test 2")]:
    y, p, _ = curves[(name, b)]
    fpr, tpr, _ = roc_curve(y, p)
    axes[0].plot(fpr, tpr, label=f"{lab} (AUC={roc_auc_score(y, p):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=1); axes[0].legend(fontsize=8)
axes[0].set_title("ROC — détection des évènements de risque"); axes[0].set_xlabel("Taux de faux positifs"); axes[0].set_ylabel("Taux de vrais positifs")
for nm, b, col, lab in [(SEL_R, "test", "#2E5A88", "test"), (SEL_R, "test2", "#EDAE49", "test 2")]:
    y, p, _ = curves[(nm, b)]
    fr, mp = calibration_curve(y, p, n_bins=8, strategy="quantile")
    axes[1].plot(mp, fr, "o-", color=col, label=f"Modèle retenu ({lab})")
axes[1].plot([0, 0.5], [0, 0.5], "k--", lw=1, label="Calibration parfaite")
axes[1].set_title(f"Calibration du modèle retenu ({'avec' if SEL_R == 'sent' else 'sans'} sentiment)"); axes[1].set_xlabel("Probabilité prédite"); axes[1].set_ylabel("Fréquence observée"); axes[1].legend(fontsize=8)
savefig(fig, "risk_01_roc_calibration")

fig, ax = plt.subplots(figsize=(7, 5))
c = coef["Avec sentiment"].sort_values()
c.plot.barh(ax=ax, color=["#66A182" if v < 0 else "#D1495B" for v in c])
ax.set_title("Coefficients de la régression logistique (variables standardisées)"); ax.set_xlabel("Effet sur le log-odds du risque")
savefig(fig, "risk_02_coefficients")

# p_risk au cours du temps (QQQ moyen des 6 titres) avec évènements
y, p, d = curves[("nosent", "test2")]
s = pd.Series(p, index=d.date.values).groupby(level=0).mean()
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(s.index, s.rolling(5).mean(), color="#D1495B", lw=1.2, label="p_risk moyen (6 titres, MM 5 j)")
ax.set_ylabel("p_risk"); ax2 = ax.twinx()
qqq = pd.read_csv(C.ETF_DIR / "QQQ.csv", parse_dates=["Date"]).set_index("Date")["Adj Close"].loc[C.OOS2_START:C.OOS2_END]
ax2.plot(qqq.index, qqq, color="#2E5A88", lw=1, label="QQQ"); ax2.set_ylabel("QQQ")
ax.set_title("Probabilité de risque estimée vs marché — test 2 (2016-07 → 2020-03, modèle sans news)")
fig.legend(loc="lower left", bbox_to_anchor=(0.07, 0.12), fontsize=8)
savefig(fig, "risk_03_prisk_timeline")
log("Étape 4 terminée.")

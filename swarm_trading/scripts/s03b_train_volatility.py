"""
Étape 3b (amélioration v3) — LSTM / RNN pour prédire l'ÉVOLUTION DE LA VOLATILITÉ des prix.

Motivation (EDA, figure ACF) : le sens du rendement est quasi imprévisible, mais son amplitude
(volatilité) est persistante, donc prévisible. Le réseau reçoit la même fenêtre de 30 jours que
l'agent technique et prédit log(volatilité réalisée des 10 prochains jours).
L'agent de risque utilise cette prévision pour dimensionner les positions (volatility targeting).

Sélection (VALIDATION 2013 uniquement) :
  * architecture LSTM ou RNN : plus faible RMSE de l'ensemble de 3 graines ;
  * utilisation par l'agent : seulement si le réseau bat la référence « persistance » (vol_20) sur la validation.
Références : persistance vol_20, persistance vol_60, régression linéaire (MCO) sur les features du dernier jour.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.linear_model import LinearRegression

from src import config as C
from src.data.features import split_mask, train_mask_with_embargo
from src.models.sequence import make_sequences, train_seq_regressor, predict_reg
from src.utils import setup_plots, savefig, save_table, save_json, Logger, set_seed

torch.set_num_threads(2)
log = Logger("s03b_train_volatility")
setup_plots(); set_seed(0)

panel = pd.read_parquet(C.DATA_PROC / "panel.parquet")
panel = panel[panel.date >= pd.Timestamp("2004-01-01")].reset_index(drop=True)
LABEL = "y_logvol"
m_tr = train_mask_with_embargo(panel, C.LSTM_TRAIN_START, C.TRAIN_END)
blocks = {"val": split_mask(panel.date, C.VAL_START, C.VAL_END), "test": split_mask(panel.date, C.TEST_START, C.TEST_END),
          "test2": split_mask(panel.date, C.OOS2_START, C.OOS2_END)}
scaler = joblib.load(C.MODELS_DIR / "tech_scaler.joblib")          # même normalisation que l'agent technique

Xtr, ytr, ktr = make_sequences(panel, m_tr, scaler, label=LABEL)
data = {k: make_sequences(panel, m, scaler, label=LABEL) for k, m in blocks.items()}
ok = ~torch.isnan(ytr)
y_mu, y_sd = float(ytr[ok].mean()), float(ytr[ok].std())          # standardisation de la cible (train uniquement)
z = lambda y: (y - y_mu) / y_sd
log("Séquences :", tuple(Xtr.shape), "cible log-vol : moyenne", round(y_mu, 3), "écart-type", round(y_sd, 3))

def metrics(y, p, name, block):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = ~np.isnan(y) & ~np.isnan(p)
    y, p = y[ok], p[ok]
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    r2 = float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    return {"Modèle": name, "Bloc": block, "RMSE (log-vol)": rmse, "R²": r2, "Corrélation": float(np.corrcoef(y, p)[0, 1]),
            "Erreur moyenne (×)": float(np.exp(np.mean(np.abs(y - p))))}

rows, preds, hist_all, meta = [], {}, {}, {}
for cell in ["lstm", "rnn"]:
    probs = {k: [] for k in data}
    for s in C.SEEDS:
        model, hist = train_seq_regressor(cell, Xtr, z(ytr), data["val"][0], z(data["val"][1]), s)
        hist_all[f"{cell}_{s}"] = hist
        torch.save(model.state_dict(), C.MODELS_DIR / f"vol_{cell}_seed{s}.pt")
        for k, (X, y, keys) in data.items():
            probs[k].append(predict_reg(model, X) * y_sd + y_mu)
        log(f"vol {cell} graine {s} : {len(hist)} époques, meilleure val MSE (standardisée) = {min(h['val_loss'] for h in hist):.4f}")
    for k, (X, y, keys) in data.items():
        p = np.mean(probs[k], axis=0)
        preds[(cell, k)] = pd.Series(p, index=keys)
        rows.append(metrics(y.numpy(), p, f"{cell.upper()} ensemble", k))

# références
feat_cols = C.TECH_FEATURES
okf = m_tr & panel[feat_cols + [LABEL]].notna().all(axis=1)
ols = LinearRegression().fit(scaler.transform(panel.loc[okf, feat_cols].to_numpy()), panel.loc[okf, LABEL])
for k, m in blocks.items():
    sub = panel[m & panel[feat_cols + [LABEL, "vol_60"]].notna().all(axis=1)]
    y = sub[LABEL].values
    rows.append(metrics(y, np.log(sub.vol_20.values), "Persistance vol_20 (référence)", k))
    rows.append(metrics(y, np.log(sub.vol_60.values), "Persistance vol_60", k))
    rows.append(metrics(y, ols.predict(scaler.transform(sub[feat_cols].to_numpy())), "Régression linéaire (dernier jour)", k))
res = pd.DataFrame(rows)
save_table(res.round(4), "volatility_all", index=False)
piv = res.pivot_table(index="Modèle", columns="Bloc", values=["RMSE (log-vol)", "R²"]).reindex(columns=["val", "test", "test2"], level=1)
save_table(piv.round(4), "volatility_comparison")
log("\n", piv.round(4).to_string())

val = res[res.Bloc == "val"].set_index("Modèle")["RMSE (log-vol)"]
SEL = "lstm" if val["LSTM ensemble"] < val["RNN ensemble"] else "rnn"
use = bool(val[f"{SEL.upper()} ensemble"] < val["Persistance vol_20 (référence)"])
log(f"Architecture retenue : {SEL} (RMSE val {val[f'{SEL.upper()} ensemble']:.4f}) ; persistance vol_20 : {val['Persistance vol_20 (référence)']:.4f} "
    f"=> utilisée par l'agent de risque : {use}")
meta = {"selected_cell": SEL, "use_vol_forecast": use, "y_mu": y_mu, "y_sd": y_sd, "horizon": C.VOL_HORIZON,
        "val_rmse": val.to_dict()}
save_json(meta, C.MODELS_DIR / "volatility_meta.json")

# ---- figures
fig, ax = plt.subplots(figsize=(11, 4))
t = "NVDA"
s = preds[(SEL, "test2")].xs(t, level="ticker")
real = panel[(panel.ticker == t)].set_index("date").loc[s.index, LABEL]
v20 = panel[(panel.ticker == t)].set_index("date").loc[s.index, "vol_20"]
ax.plot(s.index, np.exp(real) * 100, color="#30343F", lw=1, label="Volatilité réalisée des 10 jours suivants (vérité)")
ax.plot(s.index, np.exp(s) * 100, color="#D1495B", lw=1.6, label=f"Prévision {SEL.upper()} (à la date t)")
ax.plot(s.index, v20 * 100, color="#2E5A88", lw=1, ls="--", label="Volatilité passée 20 j (persistance)")
ax.set_ylabel("% annualisé"); ax.set_title(f"{t} — prévision de la volatilité à 10 jours (test 2, 2016-2020)"); ax.legend(fontsize=8)
savefig(fig, "vol_01_forecast_nvda")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
y = data["test"][1].numpy(); p = preds[(SEL, "test")].values
axes[0].scatter(np.exp(p) * 100, np.exp(y) * 100, s=3, alpha=0.3, color="#00798C")
lim = [5, 120]; axes[0].plot(lim, lim, "k--", lw=1); axes[0].set_xlim(lim); axes[0].set_ylim(lim)
axes[0].set_xlabel("Volatilité prévue (%)"); axes[0].set_ylabel("Volatilité réalisée (%)"); axes[0].set_title(f"{SEL.upper()} — prévu vs réalisé (test)")
for c in ["lstm", "rnn"]:
    for sd in C.SEEDS:
        h = pd.DataFrame(hist_all[f"{c}_{sd}"])
        axes[1].plot(h.epoch, h.val_loss, lw=1.2, label=f"{c.upper()} graine {sd}")
axes[1].set_title("Erreur de validation (MSE standardisée)"); axes[1].set_xlabel("Époque"); axes[1].legend(fontsize=7)
savefig(fig, "vol_02_scatter_curves")
log("Étape 3b terminée.")

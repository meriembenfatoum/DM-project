"""
Étape 3 — Agent d'analyse technique : LSTM vs RNN simple (+ baselines).

Découpage chronologique :
    entraînement 2005-01 → 2012-12 (moins un embargo de 5 jours), validation 2013,
    test 2014-01 → 2016-06, test 2 2016-07 → 2020-03.
Le StandardScaler est ajusté UNIQUEMENT sur les lignes d'entraînement.
Chaque architecture est entraînée avec 3 graines ; l'agent utilise la moyenne (ensemble).
Baselines : classe majoritaire (toujours « hausse »), momentum (signe de ret_20),
régression logistique sur les features du dernier jour (sans séquence).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, brier_score_loss, log_loss, balanced_accuracy_score, roc_curve
from sklearn.preprocessing import StandardScaler

from src import config as C
from src.data.features import split_mask, train_mask_with_embargo
from src.models.sequence import make_sequences, train_seq_model, predict_proba
from src.utils import setup_plots, savefig, save_table, save_json, Logger, set_seed

torch.set_num_threads(2)
log = Logger("s03_train_technical")
setup_plots(); set_seed(0)

panel = pd.read_parquet(C.DATA_PROC / "panel.parquet")
panel = panel[panel.date >= pd.Timestamp("2004-01-01")].reset_index(drop=True)   # contexte pour les premières fenêtres
m_tr = train_mask_with_embargo(panel, C.LSTM_TRAIN_START, C.TRAIN_END)
blocks = {"val": split_mask(panel.date, C.VAL_START, C.VAL_END), "test": split_mask(panel.date, C.TEST_START, C.TEST_END),
          "test2": split_mask(panel.date, C.OOS2_START, C.OOS2_END)}

scaler = StandardScaler().fit(panel.loc[m_tr, C.TECH_FEATURES].dropna().to_numpy())
joblib.dump(scaler, C.MODELS_DIR / "tech_scaler.joblib")


def metrics(y, p, name, block):
    y = np.asarray(y); ok = ~np.isnan(y); y, p = y[ok], np.asarray(p)[ok]
    yp = (p >= 0.5).astype(int)
    return {"Modèle": name, "Bloc": block, "Accuracy": accuracy_score(y, yp), "Balanced acc.": balanced_accuracy_score(y, yp),
            "AUC": roc_auc_score(y, p), "F1 (hausse)": f1_score(y, yp, zero_division=0),
            "Brier": brier_score_loss(y, p), "Log-loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), "% prédit hausse": yp.mean()}


# ---- 0) Sélection de l'horizon de prédiction sur la VALIDATION uniquement
sweep = []
for h in C.HORIZON_CANDIDATES:
    lab = f"y_up_{h}"
    Xtr_h, ytr_h, _ = make_sequences(panel, m_tr, scaler, label=lab)
    Xva_h, yva_h, _ = make_sequences(panel, blocks["val"], scaler, label=lab)
    for cell in ["lstm", "rnn"]:
        for s_ in C.SEEDS:
            mdl, _ = train_seq_model(cell, Xtr_h, ytr_h, Xva_h, yva_h, s_)
            p = predict_proba(mdl, Xva_h)
            sweep.append({"Horizon (jours)": h, "Architecture": cell.upper(), "Graine": s_, "AUC validation": roc_auc_score(yva_h.numpy(), p)})
sweep = pd.DataFrame(sweep)
sw = sweep.groupby(["Horizon (jours)", "Architecture"])["AUC validation"].agg(["mean", "std"]).round(4)
save_table(sw, "technical_horizon_selection")
H = int(sweep.groupby("Horizon (jours)")["AUC validation"].mean().idxmax())
LABEL = f"y_up_{H}"
log("Sélection de l'horizon (AUC validation moyen) :\n", sw.to_string(), "\n=> horizon retenu :", H, "jours")

Xtr, ytr, ktr = make_sequences(panel, m_tr, scaler, label=LABEL)
data = {"train": (Xtr, ytr, ktr), **{k: make_sequences(panel, m, scaler, label=LABEL) for k, m in blocks.items()}}
data1 = {"train": make_sequences(panel, m_tr, scaler, label="y_up"), **{k: make_sequences(panel, m, scaler, label="y_up") for k, m in blocks.items()}}   # pour l'évaluation à 1 jour
log("Séquences :", "train", tuple(Xtr.shape), {k: tuple(v[0].shape) for k, v in data.items()})
assert ktr.get_level_values(0).max() < pd.Timestamp(C.VAL_START), "fuite : séquence d'entraînement après le début de la validation"

rows, rows1, preds, histories, meta = [], [], {}, {}, {}
Xva, yva, _ = data["val"]
for cell in ["lstm", "rnn"]:
    seed_probs = {k: [] for k in data}
    for s in C.SEEDS:
        model, hist = train_seq_model(cell, Xtr, ytr, Xva, yva, s, log=None)
        histories[f"{cell}_{s}"] = hist
        torch.save(model.state_dict(), C.MODELS_DIR / f"{cell}_seed{s}.pt")
        log(f"{cell} seed {s}: {len(hist)} époques, meilleure val_loss={min(h['val_loss'] for h in hist):.4f}")
        for k, (X, y, keys) in data.items():
            p = predict_proba(model, X)
            seed_probs[k].append(p)
            rows.append(metrics(y.numpy(), p, f"{cell.upper()} (graine {s})", k))
    for k, (X, y, keys) in data.items():
        p = np.mean(seed_probs[k], axis=0)
        rows.append(metrics(y.numpy(), p, f"{cell.upper()} ensemble", k))
        preds[(cell, k)] = pd.Series(p, index=keys)
        y1 = data1[k][1].numpy()   # même ordre de séquences (mêmes dates/tickers)
        rows1.append(metrics(y1, p, f"{cell.upper()} ensemble", k))
    pv = preds[(cell, "val")]
    meta[cell] = {"calib": {"mu": float(pv.mean()), "sd": float(pv.std())},
                  "n_params": sum(p.numel() for p in model.parameters())}

# ---- Baselines
flat_ok = m_tr & panel[C.TECH_FEATURES + [LABEL]].notna().all(1)
lr = LogisticRegression(C=0.1, max_iter=2000).fit(scaler.transform(panel.loc[flat_ok, C.TECH_FEATURES].to_numpy()), panel.loc[flat_ok, LABEL])
for k, m in blocks.items():
    sub = panel[m & panel[C.TECH_FEATURES + [LABEL]].notna().all(1)]
    y = sub[LABEL].values
    rows.append(metrics(y, np.full(len(y), 0.999), "Toujours « hausse »", k))
    rows.append(metrics(y, np.where(sub.ret_20 > 0, 0.6, 0.4), "Momentum (signe ret_20)", k))
    rows.append(metrics(y, lr.predict_proba(scaler.transform(sub[C.TECH_FEATURES].to_numpy()))[:, 1], "Rég. logistique (dernier jour)", k))

res = pd.DataFrame(rows)
r1 = pd.DataFrame(rows1).pivot_table(index="Modèle", columns="Bloc", values=["Accuracy", "AUC"]).reindex(columns=["train", "val", "test", "test2"], level=1)
save_table(r1.round(4), "technical_eval_1day")
log("Évaluation des mêmes prédictions vs direction à 1 jour :\n", r1.round(4).to_string())
val_auc = {c: res[(res.Modèle == f"{c.upper()} ensemble") & (res.Bloc == "val")].AUC.item() for c in ["lstm", "rnn"]}
SEL = max(val_auc, key=val_auc.get)
log("AUC validation des ensembles :", val_auc, "=> architecture retenue par l'agent :", SEL)
save_table(res.round(4), "technical_all_runs", index=False)
main = res[res.Modèle.str.contains("ensemble|Toujours|Momentum|logistique")].pivot_table(index="Modèle", columns="Bloc", values=["Accuracy", "AUC", "Brier"])
main = main.reindex(columns=["train", "val", "test", "test2"], level=1)
save_table(main.round(4), "technical_comparison")
log("\n", main.round(4).to_string())
# stabilité entre graines
stab = res[res.Modèle.str.contains("graine")].assign(Arch=lambda d: d.Modèle.str.split().str[0]).groupby(["Arch", "Bloc"])[["Accuracy", "AUC"]].agg(["mean", "std"])
save_table(stab.round(4), "technical_seed_stability")
log("Stabilité entre graines :\n", stab.round(4).to_string())

# précision par ticker (LSTM ensemble, test)
pt = preds[(SEL, "test")].rename("p").reset_index().merge(panel[["date", "ticker", LABEL]], on=["date", "ticker"]).dropna()
by_t = pt.groupby("ticker").apply(lambda g: pd.Series({"Accuracy": accuracy_score(g[LABEL], g.p >= 0.5), "AUC": roc_auc_score(g[LABEL], g.p),
                                                         "% hausse réelle": g[LABEL].mean()}), include_groups=False)
save_table(by_t.round(4), "technical_by_ticker_test")
log(f"{SEL.upper()} ensemble par ticker (test) :\n", by_t.round(4).to_string())

# sauvegarde des prédictions + métadonnées
allp = pd.concat({f"{c}_{k}": s for (c, k), s in preds.items()}, axis=1)
allp.to_parquet(C.DATA_PROC / "technical_predictions.parquet")
meta["features"], meta["seq_len"], meta["seeds"] = C.TECH_FEATURES, C.SEQ_LEN, C.SEEDS
meta["horizon"], meta["label"], meta["selected_cell"], meta["val_auc"] = H, LABEL, SEL, val_auc
meta["n_train_sequences"] = int(len(Xtr))
save_json(meta, C.MODELS_DIR / "technical_meta.json")

# ---- Figures
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, cell in zip(axes, ["lstm", "rnn"]):
    for s in C.SEEDS:
        h = pd.DataFrame(histories[f"{cell}_{s}"])
        ax.plot(h.epoch, h.train_loss, lw=1.5, label=f"train (graine {s})")
        ax.plot(h.epoch, h.val_loss, lw=1.5, ls="--", label=f"validation (graine {s})")
    ax.set_title(f"{cell.upper()} — perte d'entropie croisée binaire"); ax.set_xlabel("Époque"); ax.legend(fontsize=7)
savefig(fig, "tech_01_learning_curves")

fig, ax = plt.subplots(figsize=(5.5, 5))
for (cell, k), s in preds.items():
    if k != "test":
        continue
    y = panel.set_index(["date", "ticker"]).loc[s.index, LABEL]
    fpr, tpr, _ = roc_curve(y, s)
    ax.plot(fpr, tpr, label=f"{cell.upper()} ensemble (AUC={roc_auc_score(y, s):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Aléatoire (AUC=0,5)")
ax.set_title(f"Courbe ROC — direction à {H} jours (test)"); ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Taux de vrais positifs"); ax.legend(fontsize=8)
savefig(fig, "tech_02_roc_test")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
s = preds[(SEL, "test")]
axes[0].hist(s, bins=50, color="#2E5A88"); axes[0].axvline(0.5, color="#D1495B", ls="--")
axes[0].set_title(f"Distribution de p_up ({SEL.upper()} ensemble, test)"); axes[0].set_xlabel("p_up")
y = panel.set_index(["date", "ticker"]).loc[s.index, f"fwd_ret_{H}"]
dec = pd.qcut(s, 10, labels=False)
(y.groupby(dec.values).mean() * 1e4).plot.bar(ax=axes[1], color="#00798C")
axes[1].set_title(f"Rendement moyen à {H} j par décile de p_up (test)"); axes[1].set_xlabel("Décile de p_up (0 = plus bas)"); axes[1].set_ylabel("Points de base")
savefig(fig, "tech_03_pup_deciles")
dec_tab = pd.DataFrame({"Rendement moyen (bp)": y.groupby(dec.values).mean() * 1e4, "% hausse": (y > 0).groupby(dec.values).mean() * 100, "n": y.groupby(dec.values).size()})
save_table(dec_tab.round(3), "technical_deciles_test")
log("Étape 3 terminée.")

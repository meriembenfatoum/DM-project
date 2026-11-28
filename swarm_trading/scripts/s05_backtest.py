"""
Étape 5 — Simulation du swarm complet, calibration et backtesting.

1. Calibration (VALIDATION 2013 uniquement) des paramètres de décision de chaque variante,
   critère = ratio de Sharpe :  θ (seuil du score), w_s (poids du sentiment), τ (seuil de veto du risque).
2. Évaluation hors échantillon de toutes les variantes (étude d'ablation) :
       Buy & Hold équipondéré | Technique seul | Technique + Sentiment | Technique + Risque |
       Overlay risque seul    | Swarm complet
   sur le Test (2014-01 → 2016-06, avec news) et le Test 2 (2016-07 → 2020-03, sans news, COVID-19).
3. Intervalles de confiance du Sharpe par bootstrap par blocs.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import itertools
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config as C
from src.agents.orchestrator import Swarm, SwarmArtifacts
from src.agents.sentiment_agent import NewsSentimentAgent
from src.agents.base import MessageBus
from src.backtest.metrics import perf_metrics, sharpe
from src.utils import setup_plots, savefig, save_table, save_json, Logger, PALETTE

log = Logger("s05_backtest")
setup_plots()
art = SwarmArtifacts.load()
risk_meta = json.loads((C.MODELS_DIR / "risk_meta.json").read_text(encoding="utf-8"))
TAUS = risk_meta["tau_candidates"] + [1.01]          # 1.01 = jamais de veto
THETAS = [0.0, 0.5, 1.0, 1.5, 2.0]
WS = [0.0, 0.5, 1.0]
log("Architecture technique utilisée :", art.tech_cell, "| sentiment :", art.sent_name, "| sentiment dans le risque :", art.params["use_sent_in_risk"])

# caches partagés entre simulations (les prédictions ne dépendent pas des paramètres de décision)
TECH_CACHE = {}
days_all = pd.DatetimeIndex(sorted(art.panel.date.unique()))
SENT_AGENT = NewsSentimentAgent(MessageBus(), art.sent_model, art.headlines, days_all, art.sent_name)

VARIANTS = {
    "Buy & Hold (équipondéré)": dict(mode="buy_hold", grid={}),
    "Technique seul": dict(use_sentiment=False, use_risk=False, grid={"theta": THETAS, "min_hold": C.MIN_HOLD_GRID}),
    "Technique + Sentiment": dict(use_sentiment=True, use_risk=False, grid={"theta": THETAS, "w_sent": WS, "min_hold": C.MIN_HOLD_GRID}),
    "Technique + Risque": dict(use_sentiment=False, use_risk=True, grid={"theta": THETAS, "tau": TAUS, "min_hold": C.MIN_HOLD_GRID}),
    "Overlay risque seul": dict(mode="risk_overlay", grid={"tau": TAUS}),
    "Swarm complet": dict(use_sentiment=True, use_risk=True, grid={"theta": THETAS, "w_sent": WS, "tau": TAUS, "min_hold": C.MIN_HOLD_GRID}),
}


def run(variant, start, end, record=False, **params):
    v = {k: x for k, x in VARIANTS[variant].items() if k != "grid"}
    sw = Swarm(art, **v, **params, sentiment_agent=SENT_AGENT, tech_cache=TECH_CACHE, record=record)
    hist = sw.run(start, end)
    return sw, hist


# ------------------------------------------------------------------ 1. calibration sur 2013
t0 = time.time()
grid_rows, best = [], {}
for name, spec in VARIANTS.items():
    keys = list(spec["grid"])
    combos = list(itertools.product(*spec["grid"].values())) or [()]
    scores = []
    for combo in combos:
        params = dict(zip(keys, combo))
        sw, h = run(name, C.VAL_START, C.VAL_END, **params)
        sh = sharpe(h["equity"])
        scores.append((sh, params))
        grid_rows.append({"Variante": name, **params, "Sharpe validation": sh,
                          "Rendement validation": h["equity"].iloc[-1] / h["equity"].iloc[0] - 1, "Nb transactions": len(sw.portfolio.trades)})
    sh, params = max(scores, key=lambda x: x[0])
    if name == "Swarm complet":
        # régime « sans news » : mêmes réglages que la variante Technique + Risque (calibrée sur 2013 sans sentiment)
        params = {**params, "theta_nonews": best["Technique + Risque"]["theta"], "tau_nonews": best["Technique + Risque"]["tau"]}
    best[name] = params
    log(f"{name}: {len(combos)} combinaisons, meilleur Sharpe val={sh:.3f} avec {params}")
grid = pd.DataFrame(grid_rows)
save_table(grid.round(4), "backtest_validation_grid", index=False)
save_json({**best, "use_sent_in_risk": art.params["use_sent_in_risk"]}, C.MODELS_DIR / "decision_params.json")
log(f"Calibration terminée en {time.time()-t0:.0f}s")

# ------------------------------------------------------------------ 2. évaluation hors échantillon
def block_bootstrap_sharpe(eq, n=1000, block=20, seed=0):
    r = eq.pct_change().dropna().values
    rng = np.random.default_rng(seed); out = []
    nb = int(np.ceil(len(r) / block))
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.integers(0, len(r) - block, nb)])[:len(r)]
        x = r[idx]; out.append(x.mean() / x.std() * np.sqrt(252))
    return np.quantile(out, [0.025, 0.975])

results, curves, actions = {}, {}, {}
for period, (a, b) in {"Test (2014-01 → 2016-06)": (C.TEST_START, C.TEST_END), "Test 2 (2016-07 → 2020-03, sans news)": (C.OOS2_START, C.OOS2_END)}.items():
    rows = []
    for name in VARIANTS:
        sw, h = run(name, a, b, **best[name])
        m = sw.summary(h)
        lo, hi = block_bootstrap_sharpe(h["equity"])
        m["Sharpe IC95 bas"], m["Sharpe IC95 haut"] = lo, hi
        rows.append({"Stratégie": name, **m})
        curves[(period, name)] = h
        dec = pd.DataFrame(sw.decision.decisions)
        actions[(period, name)] = dec.action.value_counts().to_dict()
        if name == "Swarm complet":
            tag = "test" if period.startswith("Test (") else "test2"
            dec.to_csv(C.TAB_DIR / f"decisions_swarm_{tag}.csv", index=False)
            pd.DataFrame(sw.portfolio.trades).to_csv(C.TAB_DIR / f"trades_swarm_{tag}.csv", index=False)
            h.to_csv(C.TAB_DIR / f"equity_swarm_{tag}.csv")
            save_json(sw.bus.stats, C.TAB_DIR / f"bus_stats_{tag}.json")
    tab = pd.DataFrame(rows).set_index("Stratégie")
    results[period] = tab
    tag = "test" if period.startswith("Test (") else "test2"
    save_table(tab.round(4), f"backtest_{tag}")
    log(f"\n=== {period} ===\n", tab.round(3).to_string())

acts = pd.DataFrame(actions).T.fillna(0).astype(int)
save_table(acts, "backtest_actions")
log("Répartition des décisions :\n", acts.to_string())

# ------------------------------------------------------------------ 2a. apport de chaque amélioration v3 (chaque version recalibrée sur 2013)
def calibrate(name, extra, grid):
    keys = list(grid); best_sh, best_p = -np.inf, None
    for combo in itertools.product(*grid.values()):
        prm = dict(zip(keys, combo))
        sw, h = run(name, C.VAL_START, C.VAL_END, **prm, **extra)
        sh = sharpe(h["equity"])
        if sh > best_sh:
            best_sh, best_p = sh, prm
    return best_p

imp_rows = []
g_sw = dict(VARIANTS["Swarm complet"]["grid"])
versions = {
    "v2 : sans amélioration": ({"use_vol_forecast": False}, {**g_sw, "min_hold": [1]}),
    "+ prévision de volatilité (LSTM/RNN)": ({"use_vol_forecast": True}, {**g_sw, "min_hold": [1]}),
    "+ prévision de vol. + durée min. de détention (v3)": ({"use_vol_forecast": True}, g_sw),
}
g_tr = dict(VARIANTS["Technique + Risque"]["grid"])
for vname, (extra, vgrid) in versions.items():
    mh = vgrid["min_hold"]
    prm = calibrate("Swarm complet", extra, vgrid)
    p_tr = calibrate("Technique + Risque", extra, {**g_tr, "min_hold": mh})       # régime « sans news », comme en section 1
    nn_ = {"theta_nonews": p_tr["theta"], "tau_nonews": p_tr["tau"]}
    for period, (a, b) in {"Test": (C.TEST_START, C.TEST_END), "Test 2": (C.OOS2_START, C.OOS2_END)}.items():
        sw, h = run("Swarm complet", a, b, **prm, **nn_, **extra)
        m = sw.summary(h)
        imp_rows.append({"Version du swarm": vname, "Période": period, "Paramètres (2013)": str({**prm, **nn_}), "Sharpe": m["Sharpe"],
                         "Max Drawdown": m["Max Drawdown"], "Rendement total": m["Rendement total"], "Turnover ann.": m["Turnover ann."],
                         "Nb transactions": m["Nb transactions"]})
for vname, extra in {"Overlay risque — volatilité passée (v2)": {"use_vol_forecast": False},
                     "Overlay risque — volatilité prévue (v3)": {"use_vol_forecast": True}}.items():
    for period, (a, b) in {"Test": (C.TEST_START, C.TEST_END), "Test 2": (C.OOS2_START, C.OOS2_END)}.items():
        sw, h = run("Overlay risque seul", a, b, **best["Overlay risque seul"], **extra)
        m = sw.summary(h)
        imp_rows.append({"Version du swarm": vname, "Période": period, "Paramètres (2013)": str(best["Overlay risque seul"]), "Sharpe": m["Sharpe"],
                         "Max Drawdown": m["Max Drawdown"], "Rendement total": m["Rendement total"], "Turnover ann.": m["Turnover ann."],
                         "Nb transactions": m["Nb transactions"]})
imp = pd.DataFrame(imp_rows)
save_table(imp.round(4), "improvements_v3", index=False)
log("Apport des améliorations :\n", imp.drop(columns=["Paramètres (2013)"]).round(3).to_string())

# ------------------------------------------------------------------ 2b. sensibilité a posteriori (NON utilisée pour choisir)
sens = []
bp = best["Swarm complet"]
for period, (a, b) in {"Test": (C.TEST_START, C.TEST_END), "Test 2": (C.OOS2_START, C.OOS2_END)}.items():
    for tau in TAUS:
        for nm in ["Swarm complet", "Overlay risque seul"]:
            prm = {**best[nm], "tau": tau, **({"tau_nonews": tau} if nm == "Swarm complet" else {})}
            sw, h = run(nm, a, b, **prm)
            m = sw.summary(h)
            sens.append({"Période": period, "Variante": nm, "τ": tau, "Sharpe": m["Sharpe"], "Max Drawdown": m["Max Drawdown"],
                         "CAGR": m["CAGR"], "Exposition moy.": m["Exposition moy."]})
sens = pd.DataFrame(sens)
save_table(sens.round(4), "backtest_tau_sensitivity_posthoc", index=False)
log("Sensibilité a posteriori au seuil de veto τ :\n", sens.round(3).to_string())

# ------------------------------------------------------------------ 3. figures
colors = dict(zip(VARIANTS, PALETTE))
for period in results:
    tag = "test" if period.startswith("Test (") else "test2"
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1.5, 1.2]})
    for name in VARIANTS:
        h = curves[(period, name)]
        lw = 2.6 if name == "Swarm complet" else 1.3
        axes[0].plot(h.index, h.equity / 1000, label=name, lw=lw, color=colors[name])
        axes[1].plot(h.index, h.drawdown * 100, lw=lw, color=colors[name])
        if name in ("Swarm complet", "Overlay risque seul", "Technique seul"):
            axes[2].plot(h.index, h.exposure * 100, lw=1.2, color=colors[name], label=name)
    axes[0].set_title(f"Valeur du portefeuille (k$) — {period}"); axes[0].legend(fontsize=8, ncol=2); axes[0].set_ylabel("k$")
    axes[1].set_title("Drawdown (%)"); axes[1].set_ylabel("%")
    axes[2].set_title("Exposition investie (%)"); axes[2].set_ylabel("%"); axes[2].legend(fontsize=7, ncol=3)
    savefig(fig, f"bt_01_equity_{tag}")

    tab = results[period]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, col, title in zip(axes, ["Sharpe", "Max Drawdown", "CAGR"], ["Ratio de Sharpe", "Maximum Drawdown", "CAGR"]):
        vals = tab[col] * (100 if col != "Sharpe" else 1)
        ax.barh(tab.index, vals, color=[colors[n] for n in tab.index])
        if col == "Sharpe":
            ax.errorbar(tab["Sharpe"], range(len(tab)), xerr=[tab["Sharpe"] - tab["Sharpe IC95 bas"], tab["Sharpe IC95 haut"] - tab["Sharpe"]], fmt="none", ecolor="k", capsize=3)
        ax.set_title(title + (" (%)" if col != "Sharpe" else "")); ax.tick_params(axis="y", labelsize=8)
        if ax is not axes[0]:
            ax.set_yticklabels([])
    fig.suptitle(f"Étude d'ablation — {period}", fontweight="bold", y=1.06)
    savefig(fig, f"bt_02_ablation_{tag}")

# heatmap de la grille de validation du swarm complet (θ × τ, w_s optimal)
g = grid[grid.Variante == "Swarm complet"]
g = g[g.w_sent == best["Swarm complet"]["w_sent"]].pivot_table(index="theta", columns="tau", values="Sharpe validation")
fig, ax = plt.subplots(figsize=(7, 3.6))
import seaborn as sns
sns.heatmap(g, annot=True, fmt=".2f", cmap="RdYlGn", ax=ax, xticklabels=[f"{t:.3f}" if t < 1 else "aucun" for t in g.columns])
ax.set_title(f"Sharpe validation 2013 — swarm complet (w_s={best['Swarm complet']['w_sent']})"); ax.set_xlabel("Seuil de veto τ"); ax.set_ylabel("Seuil de score θ")
savefig(fig, "bt_03_validation_heatmap")
log("Étape 5 terminée.")

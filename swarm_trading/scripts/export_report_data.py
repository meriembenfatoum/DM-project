"""
export_report_data.py — Rassemble TOUTES les valeurs citées dans le rapport et la présentation
à partir des fichiers de résultats (results/tables, models/*.json). Rien n'est saisi à la main :
le rapport et les slides lisent docs/build/report_data.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
import pandas as pd

from src import config as C

T = C.TAB_DIR
OUT = C.ROOT / "docs" / "build"
OUT.mkdir(parents=True, exist_ok=True)


def fr(x, d=2, pct=False, sign=False):
    """Format numérique français (virgule décimale)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    if isinstance(x, (int, np.integer)) and not pct:
        return f"{x:,}".replace(",", " ")
    v = x * 100 if pct else x
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    s = s.replace(".", ",")
    return s + (" %" if pct else "")


def table(df, fmt=None, index=True, index_name=None):
    df = df.copy()
    if index:
        df = df.reset_index()
        if index_name:
            df = df.rename(columns={df.columns[0]: index_name})
    fmt = fmt or {}
    rows = []
    for _, r in df.iterrows():
        row = []
        for c in df.columns:
            v = r[c]
            f = fmt.get(c)
            if f is None:
                row.append(fr(v) if isinstance(v, (float, np.floating)) else (fr(int(v)) if isinstance(v, (int, np.integer)) else str(v)))
            else:
                row.append(f(v))
        rows.append(row)
    return {"columns": [str(c) for c in df.columns], "rows": rows}


P = lambda d=1: (lambda v: fr(v, d, pct=True))
N = lambda d=3: (lambda v: fr(v, d))
data, S = {}, {}

# ---------------------------------------------------------------- EDA
cov = pd.read_csv(T / "eda_price_coverage.csv", index_col=0)
data["price_coverage"] = table(cov, {"Prix min": N(2), "Prix max": N(2)})
st = pd.read_csv(T / "eda_return_stats.csv", index_col=0)
st2 = st[["Moyenne (%/j)", "Vol. ann. (%)", "Asymétrie", "Kurtosis (excès)", "Min (%)", "Max (%)", "Jarque-Bera p", "ADF p (log-prix)", "ADF p (rendements)", "ACF lag1"]]
data["return_stats"] = table(st2, {"Moyenne (%/j)": N(3), "Vol. ann. (%)": N(1), "Asymétrie": N(2), "Kurtosis (excès)": N(1), "Min (%)": N(1), "Max (%)": N(1),
                                   "Jarque-Bera p": lambda v: "< 0,001" if v < 0.001 else fr(v, 3), "ADF p (log-prix)": N(3),
                                   "ADF p (rendements)": lambda v: "< 0,001" if v < 0.001 else fr(v, 3), "ACF lag1": N(3)})
S["kurt_min"], S["kurt_max"] = fr(st["Kurtosis (excès)"].min(), 1), fr(st["Kurtosis (excès)"].max(), 1)
S["vol_min"], S["vol_max"] = fr(st["Vol. ann. (%)"].min(), 1), fr(st["Vol. ann. (%)"].max(), 1)
S["nvda_min"] = fr(st.loc["NVDA", "Min (%)"], 1)
S["adf_price_min"] = fr(st["ADF p (log-prix)"].min(), 2)
spl = pd.read_csv(T / "eda_splits.csv", index_col=0)
data["splits"] = table(spl, {"% jours haussiers (y_up)": N(1), "% évènements de risque (y_risk)": N(1)})
for k, lab in [("train", "Entraînement LSTM"), ("val", "Validation"), ("test", "Test"), ("test2", "Test 2 (sans news)")]:
    S[f"up_{k}"] = fr(spl.loc[lab, "% jours haussiers (y_up)"], 1) + " %"
    S[f"risk_{k}"] = fr(spl.loc[lab, "% évènements de risque (y_risk)"], 1) + " %"
    S[f"nobs_{k}"] = fr(int(spl.loc[lab, "Observations"]))
    S[f"ndays_{k}"] = fr(int(spl.loc[lab, "Jours de bourse"]))
ic = pd.read_csv(T / "eda_feature_ic.csv", index_col=0).iloc[:, 0]
S["ic_absmax"] = fr(ic.abs().max(), 3); S["ic_absmax_feat"] = ic.abs().idxmax()
nc = pd.read_csv(T / "eda_news_classes.csv", index_col=0)
data["news_classes"] = table(nc, {"%": N(1)}, index_name="Classe")
eda = json.loads((T / "eda_summary.json").read_text(encoding="utf-8"))
S.update({k: (fr(v) if isinstance(v, int) else (fr(v, 1) if isinstance(v, float) else v)) for k, v in eda.items()})
for lab in ["neutral", "positive", "negative"]:
    S[f"pct_{lab}"] = fr(nc.loc[lab, "%"], 1) + " %"

# ---------------------------------------------------------------- Sentiment
sc = pd.read_csv(T / "sentiment_comparison.csv", index_col=0)
data["sentiment_comparison"] = table(sc[["Accuracy", "F1 macro", "F1 pondéré", "Kappa de Cohen", "F1 negative", "F1 neutral", "F1 positive", "F1 macro validation", "Temps entraînement (s)"]],
                                     {c: N(3) for c in sc.columns} | {"Temps entraînement (s)": N(1)})
sel = json.loads((C.MODELS_DIR / "sentiment_selected.json").read_text(encoding="utf-8"))
S["nb_acc"], S["nb_f1"] = fr(sc.loc["Naive Bayes (TF-IDF)", "Accuracy"], 3), fr(sc.loc["Naive Bayes (TF-IDF)", "F1 macro"], 3)
S["tr_acc"], S["tr_f1"] = fr(sc.loc["Transformer léger", "Accuracy"], 3), fr(sc.loc["Transformer léger", "F1 macro"], 3)
S["maj_acc"], S["maj_f1"] = fr(sc.loc["Classe majoritaire", "Accuracy"], 3), fr(sc.loc["Classe majoritaire", "F1 macro"], 3)
S["nb_kappa"], S["tr_kappa"] = fr(sc.loc["Naive Bayes (TF-IDF)", "Kappa de Cohen"], 3), fr(sc.loc["Transformer léger", "Kappa de Cohen"], 3)
S["nb_time"], S["tr_time"] = fr(sc.loc["Naive Bayes (TF-IDF)", "Temps entraînement (s)"], 1), fr(sc.loc["Transformer léger", "Temps entraînement (s)"], 0)
S["tr_params"] = fr(int(sel["transformer_params"]))
S["nb_val"], S["tr_val"] = fr(sel["val_f1_nb"], 3), fr(sel["val_f1_transformer"], 3)
S["nb_alpha"] = fr(sel["nb_params"]["nb__alpha"], 2); S["nb_ngram"] = "uni+bigrammes" if sel["nb_params"]["tfidf__ngram_range"][1] == 2 else "unigrammes"
S["mcn_p"] = fr(sel["mcnemar"]["p_value"], 3); S["mcn_nb"] = str(sel["mcnemar"]["nb_only_correct"]); S["mcn_tr"] = str(sel["mcnemar"]["tr_only_correct"])
S["sent_selected"] = "Naive Bayes" if sel["selected"] == "nb" else "Transformer"
S["top_words"] = {k: v[:8] for k, v in sel["top_words_nb"].items()}
for nm in ["nb", "transformer"]:
    r = pd.read_csv(T / f"sentiment_report_{nm}.csv", index_col=0)
    data[f"sentiment_report_{nm}"] = table(r.loc[["negative", "neutral", "positive", "macro avg", "weighted avg"]], {"precision": N(3), "recall": N(3), "f1-score": N(3), "support": lambda v: fr(int(v))}, index_name="Classe")
    S[f"{nm}_rec_neg"] = fr(r.loc["negative", "recall"], 3); S[f"{nm}_rec_pos"] = fr(r.loc["positive", "recall"], 3)
ds = pd.read_csv(T / "sentiment_domain_shift.csv", index_col=0)
data["domain_shift"] = table(ds, {"Part prédite": P(1), "Part dans FinancialPhraseBank": P(1)}, index_name="Classe")
S["reddit_neutral"] = fr(ds.loc["neutral", "Part prédite"], 1, pct=True)
svr = pd.read_csv(T / "sentiment_vs_returns.csv")
data["sentiment_vs_returns"] = table(svr, {"Spearman ρ": N(3), "p-value": N(3), "n": lambda v: str(int(v))}, index=False)
ex = pd.read_csv(T / "sentiment_examples_2015-08-24.csv")
data["sentiment_examples"] = table(ex, {"P(neg)": N(2), "P(neu)": N(2), "P(pos)": N(2)}, index=False)
th = pd.read_csv(T / "sentiment_transformer_history.csv")
S["tr_epochs"] = str(len(th)); S["tr_best_epoch"] = str(int(th.loc[th.val_f1_macro.idxmax(), "epoch"]))

# ---------------------------------------------------------------- Technique
hs = pd.read_csv(T / "technical_horizon_selection.csv")
hs.columns = ["Horizon (jours)", "Architecture", "AUC validation (moyenne 3 graines)", "Écart-type"]
data["horizon_selection"] = table(hs, {"AUC validation (moyenne 3 graines)": N(3), "Écart-type": N(3), "Horizon (jours)": lambda v: str(int(v))}, index=False)
tm = json.loads((C.MODELS_DIR / "technical_meta.json").read_text(encoding="utf-8"))
S["tech_cell"] = tm["selected_cell"].upper(); S["horizon"] = str(tm["horizon"])
S["val_auc_lstm"], S["val_auc_rnn"] = fr(tm["val_auc"]["lstm"], 3), fr(tm["val_auc"]["rnn"], 3)
S["n_train_seq"] = fr(int(tm["n_train_sequences"])); S["lstm_params"] = fr(int(tm["lstm"]["n_params"])); S["rnn_params"] = fr(int(tm["rnn"]["n_params"]))
tc = pd.read_csv(T / "technical_comparison.csv", header=[0, 1], index_col=0)
rows = []
for m in tc.index:
    rows.append([m] + [fr(tc.loc[m, (met, b)], 3) for met in ["AUC", "Accuracy"] for b in ["train", "val", "test", "test2"]])
data["technical_comparison"] = {"columns": ["Modèle", "AUC train", "AUC val", "AUC test", "AUC test 2", "Acc. train", "Acc. val", "Acc. test", "Acc. test 2"], "rows": rows}
for m, key in [("LSTM ensemble", "lstm"), ("RNN ensemble", "rnn"), ("Rég. logistique (dernier jour)", "lr"), ("Toujours « hausse »", "always")]:
    for b in ["train", "val", "test", "test2"]:
        for met in ["AUC", "Accuracy"]:
            v = tc.loc[m, (met, b)]
            S[f"{key}_{met.lower()}_{b}"] = fr(v, 3)
stab = pd.read_csv(T / "technical_seed_stability.csv", header=[0, 1], index_col=[0, 1])
S["seed_auc_std_max"] = fr(stab[("AUC", "std")].max(), 4)
bt = pd.read_csv(T / "technical_by_ticker_test.csv", index_col=0)
data["tech_by_ticker"] = table(bt, {"Accuracy": N(3), "AUC": N(3), "% hausse réelle": P(1)}, index_name="Ticker")
dec = pd.read_csv(T / "technical_deciles_test.csv", index_col=0)
dec.index = [f"D{i+1}" for i in dec.index]
data["tech_deciles"] = table(dec, {"Rendement moyen (bp)": N(1), "% hausse": N(1), "n": lambda v: str(int(v))}, index_name="Décile p_up")
S["dec_top"], S["dec_bottom"] = fr(dec["Rendement moyen (bp)"].iloc[-1], 1), fr(dec["Rendement moyen (bp)"].iloc[0], 1)

# ---------------------------------------------------------------- Risque
rm = pd.read_csv(T / "risk_metrics.csv")
rm2 = rm.copy(); rm2["Bloc"] = rm2["Bloc"].map({"train": "train", "val": "val", "test": "test", "test2": "test 2"})
data["risk_metrics"] = table(rm2, {"n": lambda v: str(int(v)), "Taux évènements": P(1), "AUC": N(3), "Average precision": N(3), "Brier": N(4), "Brier (taux constant)": N(4)}, index=False)
g = lambda m, b, c: rm[(rm.Modèle == m) & (rm.Bloc == b)][c].item()
for b in ["train", "val", "test", "test2"]:
    try:
        S[f"risk_ns_auc_{b}"] = fr(g("LogReg sans sentiment", b, "AUC"), 3)
    except ValueError:
        pass
    if b != "test2":
        S[f"risk_s_auc_{b}"] = fr(g("LogReg + sentiment", b, "AUC"), 3)
S["vol_only_auc_test"] = fr(g("Baseline : vol_20 seule", "test", "AUC"), 3)
coef = pd.read_csv(T / "risk_coefficients.csv", index_col=0)
odds = pd.read_csv(T / "risk_odds_ratios.csv", index_col=0)
coef["Odds ratio (+1 σ, avec sent.)"] = odds.iloc[:, 0]
data["risk_coefficients"] = table(coef, {c: N(3) for c in coef.columns}, index_name="Variable")
S["coef_vol20"], S["coef_atr"] = fr(coef.loc["vol_20", "Sans sentiment"], 2), fr(coef.loc["atr_14", "Sans sentiment"], 2)
rmeta = json.loads((C.MODELS_DIR / "risk_meta.json").read_text(encoding="utf-8"))
S["risk_C_nosent"], S["risk_C_sent"] = fr(rmeta["C_nosent"], 3), fr(rmeta["C_sent"], 3)
S["risk_val_sent"], S["risk_val_nosent"] = fr(rmeta["val_auc_sent"], 3), fr(rmeta["val_auc_nosent"], 3)
S["tau_cands"] = ", ".join(fr(t, 3) for t in rmeta["tau_candidates"])
thr = pd.read_csv(T / "risk_thresholds.csv")
data["risk_thresholds"] = table(thr, {"Quantile (val)": P(0), "τ": N(3), "% jours en veto": P(1), "Précision": N(3), "Rappel": N(3), "Lift": N(2)}, index=False)
boot = json.loads((T / "risk_sentiment_bootstrap.json").read_text(encoding="utf-8"))
S["dauc"], S["dauc_lo"], S["dauc_hi"] = fr(boot["delta_auc"], 3, sign=True), fr(boot["ci95"][0], 3, sign=True), fr(boot["ci95"][1], 3, sign=True)

# ---------------------------------------------------------------- Backtest
params = json.loads((C.MODELS_DIR / "decision_params.json").read_text(encoding="utf-8"))
prow = []
for k, v in params.items():
    if isinstance(v, dict):
        prow.append([k, ", ".join(f"{a} = {fr(b, 2) if b < 1.005 else 'aucun veto' if a.startswith('tau') else fr(b, 2)}" for a, b in v.items()) or "—"])
data["decision_params"] = {"columns": ["Variante", "Paramètres retenus (Sharpe validation 2013)"], "rows": prow}
grid = pd.read_csv(T / "backtest_validation_grid.csv")
S["n_grid"] = str(len(grid))
gbest = grid.loc[grid.groupby("Variante")["Sharpe validation"].idxmax()].set_index("Variante")
S["val_sharpe"] = {k: fr(v, 2) for k, v in gbest["Sharpe validation"].items()}
order = ["Buy & Hold (équipondéré)", "Technique seul", "Technique + Sentiment", "Technique + Risque", "Overlay risque seul", "Swarm complet"]
fm = {"Rendement total": P(1), "CAGR": P(1), "Volatilité ann.": P(1), "Sharpe": N(2), "Sortino": N(2), "Max Drawdown": P(1), "Calmar": N(2),
      "Jours gagnants": P(1), "Exposition moy.": P(1), "Turnover ann.": N(1), "Nb transactions": lambda v: str(int(v)), "Sharpe IC95 bas": N(2), "Sharpe IC95 haut": N(2)}
for tag in ["test", "test2"]:
    b = pd.read_csv(T / f"backtest_{tag}.csv", index_col=0).loc[order]
    b["IC 95 % Sharpe"] = [f"[{fr(l, 2)} ; {fr(h, 2)}]" for l, h in zip(b["Sharpe IC95 bas"], b["Sharpe IC95 haut"])]
    data[f"backtest_{tag}"] = table(b[["Rendement total", "CAGR", "Volatilité ann.", "Sharpe", "IC 95 % Sharpe", "Sortino", "Max Drawdown", "Calmar"]], fm, index_name="Stratégie")
    data[f"backtest_{tag}_extra"] = table(b[["Jours gagnants", "Exposition moy.", "Turnover ann.", "Nb transactions"]], fm, index_name="Stratégie")
    S[f"bt_{tag}"] = {s: {k: fm[k](b.loc[s, k]) for k in fm} for s in order}
    for vv in ["v1", "v2"]:
        v1 = pd.read_csv(T / f"{vv}_backtest_{tag}.csv", index_col=0)
        S[f"{vv}_{tag}"] = {s: {"Sharpe": fr(v1.loc[s, "Sharpe"], 2), "Max Drawdown": fr(v1.loc[s, "Max Drawdown"], 1, pct=True),
                               "Rendement total": fr(v1.loc[s, "Rendement total"], 1, pct=True)} for s in v1.index}
acts = pd.read_csv(T / "backtest_actions.csv", index_col=[0, 1])
acts.index = [f"{a.split(' (')[0]} — {b}" for a, b in acts.index]
data["actions"] = table(acts[["BUY", "SELL", "HOLD"]], {c: lambda v: str(int(v)) for c in ["BUY", "SELL", "HOLD"]}, index_name="Période — stratégie")
sens = pd.read_csv(T / "backtest_tau_sensitivity_posthoc.csv")
sens["τ"] = sens["τ"].map(lambda t: "aucun veto" if t > 1 else fr(t, 3))
data["tau_sensitivity"] = table(sens, {"Sharpe": N(2), "Max Drawdown": P(1), "CAGR": P(1), "Exposition moy.": P(1)}, index=False)
bus = json.loads((T / "bus_stats_test.json").read_text(encoding="utf-8"))
data["bus_stats"] = {"columns": ["Sujet (topic)", "Messages (test)"], "rows": [[k, fr(int(v))] for k, v in bus.items()]}
S["bus_total"] = fr(int(sum(bus.values())))
S["n_trades_test"] = str(len(pd.read_csv(T / "trades_swarm_test.csv")))

# ---------------------------------------------------------------- Améliorations v3
vc = pd.read_csv(T / "volatility_comparison.csv", header=[0, 1], index_col=0)
rows = [[m] + [fr(vc.loc[m, (met, b)], 3) for met in ["RMSE (log-vol)", "R²"] for b in ["val", "test", "test2"]] for m in vc.index]
data["volatility_comparison"] = {"columns": ["Modèle", "RMSE val", "RMSE test", "RMSE test 2", "R² val", "R² test", "R² test 2"], "rows": rows}
vm = json.loads((C.MODELS_DIR / "volatility_meta.json").read_text(encoding="utf-8"))
S["vol_cell"] = vm["selected_cell"].upper(); S["vol_used"] = vm["use_vol_forecast"]
sel_v = f"{vm['selected_cell'].upper()} ensemble"
for b in ["val", "test", "test2"]:
    S[f"vol_rmse_{b}"] = fr(vc.loc[sel_v, ("RMSE (log-vol)", b)], 3); S[f"vol_r2_{b}"] = fr(vc.loc[sel_v, ("R²", b)], 2)
    S[f"pers_rmse_{b}"] = fr(vc.loc["Persistance vol_20 (référence)", ("RMSE (log-vol)", b)], 3); S[f"pers_r2_{b}"] = fr(vc.loc["Persistance vol_20 (référence)", ("R²", b)], 2)
imp = pd.read_csv(T / "improvements_v3.csv")
data["improvements"] = table(imp.drop(columns=["Paramètres (2013)"]), {"Sharpe": N(2), "Max Drawdown": P(1), "Rendement total": P(1), "Turnover ann.": N(1), "Nb transactions": lambda v: str(int(v))}, index=False)
S["imp"] = {f"{r['Version du swarm']}|{r['Période']}": {"Sharpe": fr(r["Sharpe"], 2), "MDD": fr(r["Max Drawdown"], 1, pct=True), "Ret": fr(r["Rendement total"], 1, pct=True), "TO": fr(r["Turnover ann."], 1)} for _, r in imp.iterrows()}
S["min_hold"] = str(params["Swarm complet"].get("min_hold", 1))
S["sw_theta"] = fr(params["Swarm complet"]["theta"], 2); S["sw_wsent"] = fr(params["Swarm complet"]["w_sent"], 2)
S["sw_tau"] = fr(params["Swarm complet"]["tau"], 3) if params["Swarm complet"]["tau"] < 1 else "aucun veto"

# démo
for f in ["demo_2015-08-24_AAPL.md", "demo_2020-03-16_NVDA.md"]:
    S[f.replace(".md", "")] = (C.LOG_DIR / f).read_text(encoding="utf-8").splitlines()

(OUT / "report_data.json").write_text(json.dumps({"tables": data, "S": S}, ensure_ascii=False, indent=1), encoding="utf-8")
print("OK", len(data), "tables,", len(S), "valeurs")

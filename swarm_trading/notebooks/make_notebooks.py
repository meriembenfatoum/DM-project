"""
make_notebooks.py — Génère les notebooks Jupyter du projet (un par étape).
    python notebooks/make_notebooks.py
Puis ouvrir les notebooks avec Jupyter (jupyter notebook / jupyter lab / VS Code) et exécuter
« Run All ». Les graphiques s'affichent directement sous les cellules.
"""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

SETUP = """# Configuration : rend le dossier du projet importable et active l'affichage des graphiques
import sys, os
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
%matplotlib inline
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
pd.set_option("display.width", 200, "display.max_columns", 30)
from IPython.display import Image, display, Markdown
T = ROOT / "results" / "tables"; F = ROOT / "results" / "figures"
print("Projet :", ROOT)"""

def show_fig(*names):
    return code("\n".join(f'display(Image(filename=str(F / "{n}")))' for n in names))

NB = {
"01_Donnees_EDA.ipynb": [
    md("# Étape 1 — Données, nettoyage, exploration (EDA) et feature engineering\n\n"
       "**Objectif :** charger les CSV du *Stock Market Dataset* (Jackson Crow) et les corpus de news, nettoyer, "
       "analyser statistiquement les rendements, puis construire les indicateurs techniques et les labels **sans fuite de données**.\n\n"
       "Le script `scripts/s01_prepare_eda.py` fait tout ; ses graphiques s'affichent ci-dessous et sont aussi enregistrés dans `results/figures/`."),
    code(SETUP),
    md("## 1.1 Exécution de l'étape"),
    code("%run scripts/s01_prepare_eda.py"),
    md("## 1.2 Tableaux de résultats\nCouverture des fichiers de prix et statistiques des rendements journaliers :"),
    code('display(pd.read_csv(T / "eda_price_coverage.csv", index_col=0))\ndisplay(pd.read_csv(T / "eda_return_stats.csv", index_col=0).round(3))'),
    md("**Lecture :** kurtosis très supérieure à 0 → queues épaisses (krachs plus fréquents qu'une loi normale) ; "
       "test ADF : les log-prix ne sont pas stationnaires, les rendements le sont → on modélise des rendements."),
    code('display(pd.read_csv(T / "eda_splits.csv", index_col=0))'),
    md("**Découpage chronologique :** entraînement ≤ 2012, validation 2013, test 2014-01 → 2016-06, test 2 2016-07 → 2020-03. "
       "≈ 50 % de jours haussiers partout : la direction journalière est presque un pile ou face."),
    md("## 1.3 Aperçu du panel de features\nChaque ligne = (date, ticker). Les colonnes `fwd_*` et `y_*` sont des **labels** (futur) : "
       "elles ne sont jamais données aux agents."),
    code('panel = pd.read_parquet(ROOT / "data/processed/panel.parquet")\nprint(panel.shape)\npanel[panel.date >= "2015-01-02"].head(8)'),
],
"02_Agent_Sentiment.ipynb": [
    md("# Étape 2 — Agent de sentiment : Naive Bayes contre Transformer léger\n\n"
       "* **Naive Bayes** (TF-IDF uni+bigrammes) : compte les mots typiques de chaque classe.\n"
       "* **Transformer** (2 couches, 4 têtes d'attention, entraîné depuis zéro) : chaque mot « regarde » les autres.\n\n"
       "Entraînement sur *Sentiment Analysis for Financial News* (phrases annotées), puis application aux titres **datés** "
       "(*Daily News for Stock Market Prediction*) pour obtenir un sentiment par jour de bourse. ⏱ ≈ 2 minutes (Transformer)."),
    code(SETUP),
    code("%run scripts/s02_train_sentiment.py"),
    md("## Comparaison des modèles (jeu de test)"),
    code('display(pd.read_csv(T / "sentiment_comparison.csv", index_col=0).round(3))\nimport json\nsel = json.loads((ROOT / "models/sentiment_selected.json").read_text(encoding="utf-8"))\nprint("Modèle retenu par l\'agent :", sel["selected"], "| McNemar p =", round(sel["mcnemar"]["p_value"], 4))\nprint("Mots les plus négatifs :", sel["top_words_nb"]["negative"][:8])\nprint("Mots les plus positifs :", sel["top_words_nb"]["positive"][:8])'),
    md("## Essayez vous-même le modèle"),
    code('import joblib\nnb = joblib.load(ROOT / "models/sentiment_nb.joblib")\nphrases = ["Operating profit rose to EUR 13.1 mn", "The company issued a profit warning", "Shares were unchanged", "Profit did not rise"]\nP = nb.predict_proba(phrases)\npd.DataFrame(P, columns=["neg", "neu", "pos"], index=phrases).round(3)'),
    md("Remarquez la dernière phrase : Naive Bayes ignore l'ordre des mots, donc « did not rise » est mal compris. C'est la limite d'un modèle « sac de mots »."),
    code('display(pd.read_csv(T / "sentiment_domain_shift.csv", index_col=0))\ndisplay(pd.read_csv(T / "sentiment_vs_returns.csv"))'),
],
"03_Agent_Technique_LSTM_RNN.ipynb": [
    md("# Étape 3 — Agent d'analyse technique : LSTM contre RNN simple\n\n"
       "Entrée : fenêtre des **30 derniers jours** de 14 indicateurs ; sortie : P(hausse). "
       "On choisit d'abord l'horizon (1, 5 ou 10 jours) **sur la validation uniquement**, puis on entraîne 3 graines par architecture. ⏱ ≈ 1-2 minutes."),
    code(SETUP),
    code("%run scripts/s03_train_technical.py"),
    md("## Résultats"),
    code('display(pd.read_csv(T / "technical_horizon_selection.csv"))\ndisplay(pd.read_csv(T / "technical_comparison.csv", header=[0, 1], index_col=0).round(3))'),
    md("**Lecture :** AUC ≈ 0,54-0,55 sur l'entraînement mais ≈ 0,48-0,49 en test (0,5 = hasard) : le réseau apprend du bruit. "
       "Résultat cohérent avec l'efficience des marchés à l'horizon journalier."),
    md("## Amélioration v3 — le même type de réseau prédit la VOLATILITÉ des 10 prochains jours\n"
       "La direction est imprévisible, mais l'amplitude des mouvements est persistante : on entraîne un LSTM/RNN en régression."),
    code("%run scripts/s03b_train_volatility.py"),
    code('display(pd.read_csv(T / "volatility_comparison.csv", header=[0, 1], index_col=0).round(3))'),
    md("## Le modèle en action\nPrédiction de l'ensemble RNN pour AAPL sur les derniers jours du test :"),
    code('import torch, joblib, json, numpy as np\nfrom src import config as C\nfrom src.models.sequence import SeqClassifier, make_sequences, predict_proba\nfrom src.data.features import split_mask\nmeta = json.loads((ROOT / "models/technical_meta.json").read_text(encoding="utf-8"))\ncell = meta["selected_cell"]\nscaler = joblib.load(ROOT / "models/tech_scaler.joblib")\nmodels = []\nfor s in C.SEEDS:\n    m = SeqClassifier(len(C.TECH_FEATURES), cell); m.load_state_dict(torch.load(ROOT / f"models/{cell}_seed{s}.pt")); models.append(m)\npanel = pd.read_parquet(ROOT / "data/processed/panel.parquet")\nsub = panel[(panel.ticker == "AAPL") & (panel.date >= "2016-01-01")].copy()\nX, y, keys = make_sequences(sub, split_mask(sub.date, "2016-06-01", "2016-06-30"), scaler)\np = np.mean([predict_proba(m, X) for m in models], axis=0)\npd.DataFrame({"p_up": p.round(3), "réel (1=hausse)": y.numpy()}, index=keys)'),
],
"04_Agent_Risque_LogReg.ipynb": [
    md("# Étape 4 — Agent de risque : régression logistique\n\n"
       "Cible : `y_risk = 1` si le rendement des 5 prochains jours est inférieur à −1 écart-type récent. "
       "Deux variantes (avec / sans features de sentiment) ; la validation choisit laquelle l'agent utilise."),
    code(SETUP),
    code("%run scripts/s04_train_risk.py"),
    code('display(pd.read_csv(T / "risk_metrics.csv").round(3))\ndisplay(pd.read_csv(T / "risk_coefficients.csv", index_col=0).round(3))'),
    md("**Lecture :** AUC test ≈ 0,62 : c'est le seul agent avec un vrai pouvoir prédictif. Ajouter le sentiment dégrade l'AUC, "
       "donc l'agent utilise la variante sans sentiment. Un coefficient positif = facteur de risque ; exp(coef) = odds ratio."),
    md("## Expliquer une évaluation de risque"),
    code('import joblib\nrisk = joblib.load(ROOT / "models/risk_logreg_nosent.joblib")\nrow = panel = pd.read_parquet(ROOT / "data/processed/panel.parquet")\nrow = panel[(panel.ticker == "NVDA") & (panel.date == "2015-08-24")][risk.features].values[0]\nprint("p_risk =", round(float(risk.predict_proba(row.reshape(1, -1))[0]), 3))\npd.DataFrame(risk.explain(row)[:5], columns=["variable", "contribution au logit"])'),
],
"05_Backtest_Swarm.ipynb": [
    md("# Étape 5 — Simulation du swarm et backtesting\n\n"
       "1. Calibration des paramètres de décision (θ, w_s, τ) sur **2013 uniquement** (Sharpe).\n"
       "2. Étude d'ablation : Buy & Hold, Technique seul, Technique + Sentiment, Technique + Risque, Overlay risque, Swarm complet.\n"
       "3. Évaluation sur le test (2014-2016) et le test 2 (2016-2020, krach COVID). Frais de 10 pb. ⏱ ≈ 2 minutes."),
    code(SETUP),
    code("%run scripts/s05_backtest.py"),
    md("## Tableaux de performance"),
    code('cols = ["Rendement total", "CAGR", "Volatilité ann.", "Sharpe", "Sharpe IC95 bas", "Sharpe IC95 haut", "Max Drawdown", "Calmar", "Exposition moy.", "Nb transactions"]\nfor tag, nom in [("test", "Test 2014-01 → 2016-06"), ("test2", "Test 2 2016-07 → 2020-03 (sans news)")]:\n    display(Markdown(f"### {nom}"))\n    display(pd.read_csv(T / f"backtest_{tag}.csv", index_col=0)[cols].round(3))'),
    code('display(Markdown("### Apport des améliorations v3 (volatilité prévue + durée minimale de détention)"))\ndisplay(pd.read_csv(T / "improvements_v3.csv").drop(columns=["Paramètres (2013)"]).round(3))'),
    md("**Lecture :** la gestion du risque réduit fortement le drawdown maximal ; les signaux technique et sentiment "
       "n'apportent pas d'avantage robuste ; les intervalles de confiance du Sharpe se chevauchent (pas de différence significative)."),
],
"06_Demo_Swarm.ipynb": [
    md("# Étape 6 — Démonstration du système multi-agents\n\n"
       "On assemble les 6 agents autour du `MessageBus`, on simule jusqu'à une date, et on affiche **tous les messages** échangés "
       "ce jour-là, puis la décision motivée. Modifiez `DATE` et `TICKER` pour explorer d'autres journées."),
    code(SETUP),
    code('from src.agents.orchestrator import Swarm, SwarmArtifacts\nart = SwarmArtifacts.load()\nparams = art.params["Swarm complet"]\nprint("Paramètres calibrés sur 2013 :", params)'),
    md("## Topologie du bus : qui écoute quoi"),
    code('sw = Swarm(art, **params)\nfor topic, agents in sw.bus.topology().items():\n    print(f"{topic:<18} -> {\', \'.join(agents)}")'),
    md("## Une journée de crise : 24 août 2015 (« lundi noir » chinois)"),
    code('DATE, TICKER = pd.Timestamp("2015-08-24"), "AAPL"\nsw = Swarm(art, **params, record=True, record_filter=lambda m: m.date == DATE and m.ticker in (None, TICKER))\nhist = sw.run(DATE - pd.Timedelta(days=30), DATE)\nfor m in sw.bus.log:\n    pl = {k: v for k, v in m.payload.items() if k not in ("features", "window", "weights")}\n    print(f"{m.msg_id:>5} | {m.sender:<22} -> {m.topic:<17} | {str(pl)[:150]}")'),
    code('dec = pd.DataFrame([d for d in sw.decision.decisions if d["date"] == DATE])\ndisplay(dec[["ticker", "action", "target", "score", "p_up", "p_risk", "why"]])'),
    md("## Courbe de valeur du swarm sur le test 2"),
    code('import matplotlib.pyplot as plt\nsw2 = Swarm(art, **params)\nh = sw2.run("2016-07-01", "2020-03-31")\nfig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)\nax[0].plot(h.index, h.equity); ax[0].set_title("Valeur du portefeuille du swarm ($)")\nax[1].fill_between(h.index, h.drawdown * 100, 0, color="#D1495B"); ax[1].set_title("Drawdown (%)")\nplt.show()\nprint(sw2.summary(h))'),
],
"07_Galerie_Figures.ipynb": [
    md("# Galerie de tous les graphiques\nCe notebook affiche simplement les images déjà enregistrées dans `results/figures/` (après `python run_all.py`)."),
    code(SETUP),
    code('for f in sorted(F.glob("*.png")):\n    display(Markdown(f"**{f.name}**"))\n    display(Image(filename=str(f), width=900))'),
],
}

for name, cells in NB.items():
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, HERE / name)
    print("écrit", name)

"""
make_single_notebook.py — Construit Projet_Swarm_Trading_COMPLET.ipynb : UN SEUL fichier qui contient
tout le code source du projet, télécharge les données (avec vérification MD5), exécute toutes les étapes
et affiche les graphiques et les résultats.
"""
from pathlib import Path
import hashlib
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

SW = "https://raw.githubusercontent.com/com-480-data-visualization/StocksWise/3e85a9aa81f95985b1b7bd731e99e280951430cf/data"
NEWS = "https://raw.githubusercontent.com/isaaccs/sentiment-analysis-for-financial-news/d8c59830e8960b30f63ec3ef60e09bcd99667b6d/all-data.csv"
RED = "https://raw.githubusercontent.com/victorchennn/StockMarket-Prediction/e51cf89c8bec3674c17ff77c33cbb2217c142c27/data/RedditNews.csv"
files = {f"stocks/{t}.csv": f"{SW}/stocks/{t}.csv" for t in ["AAPL", "MSFT", "AMZN", "GOOG", "NVDA", "INTC"]}
files["etfs/QQQ.csv"] = f"{SW}/etfs/QQQ.csv"
files["news/all-data.csv"] = NEWS
files["news/RedditNews.csv"] = RED
md5 = {k: hashlib.md5((ROOT / "data/raw" / k).read_bytes()).hexdigest() for k in files}
data_table = "\n".join(f'    "{k}": ("{u}", "{md5[k]}"),' for k, u in files.items())

SOURCES = [  # (chemin, description pédagogique)
    ("src/config.py", "Tous les paramètres : chemins, univers, dates des découpages, hyperparamètres, coûts."),
    ("src/utils.py", "Graine aléatoire, journalisation, style et affichage des graphiques (inline dans ce notebook)."),
    ("src/data/loader.py", "Chargement et nettoyage des CSV (prix ajustés, doublons, titres Reddit)."),
    ("src/data/features.py", "Indicateurs techniques (passé uniquement), labels (futur), découpage avec embargo."),
    ("src/models/sentiment.py", "Naive Bayes (TF-IDF) et Transformer léger pour le sentiment."),
    ("src/models/sequence.py", "Réseaux récurrents LSTM / RNN, fabrication des séquences de 30 jours, entraînement."),
    ("src/models/risk.py", "Régression logistique de risque : choix de C, coefficients, explication d'une prédiction."),
    ("src/backtest/metrics.py", "Sharpe, Sortino, Maximum Drawdown, Calmar…"),
    ("src/agents/base.py", "Infrastructure multi-agents : Message, MessageBus (publish/subscribe), Agent."),
    ("src/agents/market_data_agent.py", "Agent 1 — données de marché (sans aucune colonne du futur)."),
    ("src/agents/sentiment_agent.py", "Agent 2 — sentiment journalier des titres, décalé d'au moins un jour."),
    ("src/agents/technical_agent.py", "Agent 3 — analyse technique par ensemble de réseaux récurrents."),
    ("src/agents/risk_agent.py", "Agent 4 — gestion du risque : p_risk, veto, volatility targeting, frein."),
    ("src/agents/decision_agent.py", "Agent 5 — fusion des avis et décision BUY / SELL / HOLD justifiée."),
    ("src/agents/portfolio_agent.py", "Agent 6 — exécution des ordres, frais, valorisation, boucle de rétroaction."),
    ("src/agents/orchestrator.py", "Assemblage du swarm et horloge de simulation."),
    ("scripts/s01_prepare_eda.py", "Étape 1 — préparation des données et EDA."),
    ("scripts/s02_train_sentiment.py", "Étape 2 — entraînement et comparaison des modèles de sentiment."),
    ("scripts/s03_train_technical.py", "Étape 3 — sélection de l'horizon, LSTM contre RNN, baselines."),
    ("scripts/s03b_train_volatility.py", "Étape 3b (amélioration v3) — le LSTM/RNN prédit la volatilité des 10 prochains jours."),
    ("scripts/s04_train_risk.py", "Étape 4 — régression logistique de risque."),
    ("scripts/s05_backtest.py", "Étape 5 — calibration sur 2013, ablation et backtests."),
    ("scripts/s06_demo.py", "Étape 6 — démonstration commentée d'une journée."),
    ("scripts/make_diagrams.py", "Diagrammes d'architecture."),
    ("tests/test_swarm.py", "Tests automatiques : bus, absence de fuite de données, comptabilité."),
    ("app.py", "Interface web Streamlit (8 pages) : utilise les agents et les modèles entraînés."),
]

cells = [
md("""# Swarm de Trading Quantitatif & Gestion du Risque — projet complet en un seul fichier

Ce notebook contient **tout le projet** :

1. **Installation** des bibliothèques (si besoin).
2. **Téléchargement des données** (Stock Market Dataset de Jackson Crow + news Kaggle), avec vérification MD5.
3. **Code source complet** : chaque cellule `%%writefile` recrée un fichier du projet (`src/`, `scripts/`, `tests/`).
4. **Exécution** de toutes les étapes : EDA → sentiment (Naive Bayes / Transformer) → technique (LSTM / RNN) →
   risque (régression logistique) → backtest du swarm → démonstration. Les graphiques s'affichent sous les cellules.

**Utilisation :** ouvrez ce fichier dans Jupyter Notebook, JupyterLab, VS Code ou Google Colab, puis *Run All*
(≈ 6-8 minutes sur un ordinateur portable, sans GPU). Le projet est créé dans un dossier `swarm_trading/`
à côté du notebook.

> Architecture : 6 agents (MarketData, Sentiment, Technique, Risque, Décision, Portefeuille) qui ne
> communiquent **que par messages** via un `MessageBus` publish/subscribe."""),
md("## 0. Installation et dossier de travail"),
code("""# Décommentez la ligne suivante si une bibliothèque manque (Google Colab : torch est déjà installé)
# %pip install numpy pandas pyarrow scikit-learn torch scipy statsmodels matplotlib seaborn joblib pytest

import os, sys
from pathlib import Path
BASE = Path.cwd()
PROJECT = BASE / "swarm_trading" if BASE.name != "swarm_trading" else BASE
for d in ["src/data", "src/models", "src/agents", "src/backtest", "scripts", "tests", "data/raw/stocks",
          "data/raw/etfs", "data/raw/news", "data/processed", "models", "results/figures", "results/tables", "results/logs"]:
    (PROJECT / d).mkdir(parents=True, exist_ok=True)
for pkg in ["src", "src/data", "src/models", "src/agents", "src/backtest"]:
    (PROJECT / pkg / "__init__.py").touch()
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT))
%matplotlib inline
import warnings; warnings.filterwarnings("ignore")
print("Dossier du projet :", PROJECT)"""),
md("""## 1. Téléchargement et vérification des données

Kaggle exige un compte ; nous utilisons des **copies publiques GitHub des datasets Kaggle d'origine**, figées sur
une version précise (commit). Chaque fichier est vérifié par son empreinte **MD5** : si un octet diffère, le notebook
s'arrête. Si les fichiers sont déjà présents, ils ne sont pas re-téléchargés.

| Dataset Kaggle | Fichiers | Rôle |
|---|---|---|
| jacksoncrow/stock-market-dataset | 6 actions + QQQ | prix et indicateurs |
| ankurzing/sentiment-analysis-for-financial-news | all-data.csv (4 846 phrases annotées) | entraîner le sentiment |
| aaron7sun/stocknews | RedditNews.csv (titres datés 2008-2016) | sentiment journalier |"""),
code(f"""import hashlib, urllib.request

DATA = {{
{data_table}
}}

for rel, (url, expected) in DATA.items():
    dest = PROJECT / "data" / "raw" / rel
    if not dest.exists() or hashlib.md5(dest.read_bytes()).hexdigest() != expected:
        print("téléchargement :", rel)
        urllib.request.urlretrieve(url, dest)
    got = hashlib.md5(dest.read_bytes()).hexdigest()
    assert got == expected, f"MD5 incorrect pour {{rel}} : {{got}}"
    print(f"OK  {{rel:<22}} {{dest.stat().st_size:>10,}} octets  md5={{got}}")"""),
md("## 2. Code source du projet\nChaque cellule ci-dessous écrit un fichier du projet. Lisez-les dans l'ordre : configuration → données → modèles → agents → scripts."),
]
section = None
for rel, desc in SOURCES:
    sec = {"src/config.py": "### 2.1 Configuration et utilitaires", "src/data/loader.py": "### 2.2 Données et features",
           "src/models/sentiment.py": "### 2.3 Modèles (sentiment, LSTM/RNN, risque) et métriques",
           "src/agents/base.py": "### 2.4 Le système multi-agents", "scripts/s01_prepare_eda.py": "### 2.5 Scripts des étapes",
           "tests/test_swarm.py": "### 2.6 Tests automatiques", "app.py": "### 2.7 Interface web"}.get(rel)
    if sec:
        cells.append(md(sec))
    cells.append(md(f"**`{rel}`** — {desc}"))
    cells.append(code(f"%%writefile {rel}\n" + (ROOT / rel).read_text(encoding="utf-8").rstrip() + "\n"))

cells += [
md("## 3. Exécution du pipeline\nLes graphiques s'affichent sous chaque cellule et sont aussi enregistrés dans `results/figures/`."),
md("### 3.1 Tests automatiques (absence de fuite de données, bus, comptabilité)"),
code("""import subprocess
print(subprocess.run([sys.executable, "-m", "pytest", "-q", "tests", "-W", "ignore", "-p", "no:cacheprovider"],
                     capture_output=True, text=True).stdout[-600:])"""),
md("### 3.2 Étape 1 — données, EDA, features"),
code("%run scripts/s01_prepare_eda.py"),
md("### 3.3 Étape 2 — sentiment : Naive Bayes contre Transformer (≈ 2 min)"),
code("%run scripts/s02_train_sentiment.py"),
md("### 3.4 Étape 3 — technique : LSTM contre RNN (≈ 1-2 min)"),
code("%run scripts/s03_train_technical.py"),
md("### 3.4 bis Amélioration v3 — le RNN/LSTM prédit la volatilité (≈ 30 s)"),
code("%run scripts/s03b_train_volatility.py"),
md("### 3.5 Étape 4 — risque : régression logistique"),
code("%run scripts/s04_train_risk.py"),
md("### 3.6 Étape 5 — calibration (2013) et backtests du swarm (≈ 2 min)"),
code("%run scripts/s05_backtest.py"),
md("### 3.7 Diagrammes d'architecture"),
code("%run scripts/make_diagrams.py"),
md("## 4. Résultats principaux"),
code("""import pandas as pd
from IPython.display import display, Markdown
T = PROJECT / "results" / "tables"
display(Markdown("**Sentiment (test)**")); display(pd.read_csv(T / "sentiment_comparison.csv", index_col=0)[["Accuracy", "F1 macro", "Kappa de Cohen"]].round(3))
display(Markdown("**Technique (AUC, 0,5 = hasard)**")); display(pd.read_csv(T / "technical_comparison.csv", header=[0, 1], index_col=0)["AUC"].round(3))
display(Markdown("**Prévision de volatilité (v3)**")); display(pd.read_csv(T / "volatility_comparison.csv", header=[0, 1], index_col=0).round(3))
display(Markdown("**Apport des améliorations v3**")); display(pd.read_csv(T / "improvements_v3.csv").drop(columns=["Paramètres (2013)"]).round(3))
display(Markdown("**Risque**")); display(pd.read_csv(T / "risk_metrics.csv")[["Modèle", "Bloc", "AUC", "Average precision"]].round(3))
cols = ["Rendement total", "CAGR", "Sharpe", "Sharpe IC95 bas", "Sharpe IC95 haut", "Max Drawdown", "Exposition moy.", "Nb transactions"]
for tag, nom in [("test", "Test 2014-01 → 2016-06"), ("test2", "Test 2 2016-07 → 2020-03 (sans news, krach COVID)")]:
    display(Markdown(f"**Backtest — {nom}**")); display(pd.read_csv(T / f"backtest_{tag}.csv", index_col=0)[cols].round(3))"""),
md("""**Conclusions :** Naive Bayes bat le Transformer entraîné depuis zéro ; les réseaux récurrents n'ont pas de pouvoir
prédictif hors échantillon sur la direction journalière ; la régression logistique de risque est le composant le plus
utile ; la gestion du risque divise le drawdown maximal par 2 à 4, mais aucune stratégie n'a un Sharpe
significativement supérieur au Buy & Hold."""),
md("## 5. Démonstration : les messages échangés pendant une journée de crise"),
code("%run scripts/s06_demo.py --date 2015-08-24 --ticker AAPL"),
code("%run scripts/s06_demo.py --date 2020-03-16 --ticker NVDA"),
md("""## 6. À vous de jouer
Changez la date et le ticker (jours de bourse entre 2013 et 2020, tickers : AAPL, MSFT, AMZN, GOOG, NVDA, INTC) :"""),
code("%run scripts/s06_demo.py --date 2016-06-24 --ticker MSFT"),
md("""## 7. Interface web
Une fois tout exécuté, lancez l'interface **dans un terminal**, depuis le dossier `swarm_trading/` créé par ce notebook :

```
pip install streamlit
streamlit run app.py
```
Le navigateur s'ouvre sur http://localhost:8501 (8 pages : données, agents, simulation du swarm, backtest interactif, résultats).
La cellule suivante vérifie seulement que l'interface démarre sans erreur, sans l'ouvrir."""),
code("""from streamlit.testing.v1 import AppTest
at = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=300).run()
print("Interface OK" if not at.exception else at.exception)"""),
]

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "Projet_Swarm_Trading_COMPLET.ipynb"
nbf.write(nb, out)
print("écrit", out, len(cells), "cellules")

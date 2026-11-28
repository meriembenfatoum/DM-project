# Swarm de Trading Quantitatif & Gestion du Risque
 
Projet universitaire (IA / Machine Learning) : un **système multi-agents** (swarm) qui automatise des décisions
d'investissement **BUY / SELL / HOLD** sur 6 actions technologiques du NASDAQ, en combinant :
 
| Agent | Technique | Rôle |
|---|---|---|
| `MarketDataAgent` | Pandas / NumPy | charge et nettoie les prix (Jackson Crow), calcule 14 indicateurs techniques |
| `TechnicalAnalysisAgent` | **LSTM / RNN** (PyTorch) | estime P(hausse du lendemain) à partir des 30 derniers jours |
| `NewsSentimentAgent` | **Naive Bayes** vs **Transformer** léger | note le sentiment des titres de presse datés |
| `RiskManagementAgent` | **Régression logistique** + volatility targeting | estime P(forte baisse sur 5 j), fixe la taille max des positions, frein de drawdown |
| `DecisionAgent` | règle de fusion calibrée | combine les avis → BUY / SELL / HOLD + justification |
| `PortfolioAgent` | simulateur | exécute les ordres (frais 10 pb), valorise le portefeuille, renvoie son état au risque |
 
Les agents **ne s'appellent jamais directement** : ils communiquent uniquement par messages via un `MessageBus`
(publish/subscribe). Voir `results/figures/arch_01_architecture.png` et `arch_02_sequence.png`.
 
---
 
## 1. Installation
 
```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt    # PyTorch CPU suffit (aucun GPU requis)
```
 
Les données brutes sont incluses dans `data/raw/` (≈ 25 Mo) ; leur provenance et leurs empreintes MD5 sont décrites
dans `data/SOURCES.md`.
 
## 2. Exécution
 
```bash
python run_all.py              # pipeline complet (≈ 15 min)
python -m pytest -q tests/     # 7 tests : bus, absence de fuite de données, comptabilité
python scripts/make_diagrams.py
```
 
Étapes (exécutables séparément) :
 
| Script | Contenu | Sorties principales |
|---|---|---|
| `scripts/s01_prepare_eda.py` | nettoyage, features, labels, EDA | `data/processed/panel.parquet`, `results/figures/eda_*` |
| `scripts/s02_train_sentiment.py` | Naive Bayes vs Transformer, sentiment journalier | `models/sentiment_*`, `results/tables/sentiment_*` |
| `scripts/s03_train_technical.py` | sélection d'horizon, LSTM vs RNN (×3 graines), baselines | `models/{lstm,rnn}_seed*.pt`, `results/tables/technical_*` |
| `scripts/s03b_train_volatility.py` | **amélioration v3** : LSTM/RNN qui prédit la volatilité des 10 prochains jours | `models/vol_*.pt`, `results/tables/volatility_*` |
| `scripts/s04_train_risk.py` | régression logistique avec / sans sentiment | `models/risk_logreg_*.joblib`, `results/tables/risk_*` |
| `scripts/s05_backtest.py` | calibration sur 2013, ablation, backtests | `results/tables/backtest_*`, `results/figures/bt_*` |
| `scripts/s06_demo.py` | démonstration commentée d'une journée | `results/logs/demo_*.md` |
 
### Démonstration
 
```bash
python scripts/s06_demo.py --date 2015-08-24 --ticker AAPL   # « lundi noir » chinois (avec news)
python scripts/s06_demo.py --date 2016-06-24 --ticker MSFT   # lendemain du vote du Brexit
python scripts/s06_demo.py --date 2020-03-16 --ticker NVDA   # krach COVID-19 (sans news)
```
La démo affiche la topologie du bus, chaque message échangé ce jour-là (émetteur → sujet → contenu) et la décision
motivée de chaque agent.
 
## 2 ter. Interface web (Streamlit)
 
```bash
pip install streamlit          # déjà dans requirements.txt
python run_all.py              # une seule fois : entraîne les modèles (≈ 15 min)
streamlit run app.py           # ouvre http://localhost:8501 dans le navigateur
```
 
| Page | Contenu |
|---|---|
| Accueil | objectif, architecture, modèles, chiffres clés |
| Données (EDA) | prix, volatilité, distribution des rendements d'un titre |
| Agent Sentiment | tester Naive Bayes sur une phrase ; titres et sentiment d'un jour |
| Agent Technique | probabilité de hausse du RNN pour un titre et une période |
| Agent Risque | p_risk, poids maximal, variables explicatives d'un jour |
| Simulation du swarm | messages échangés par les 6 agents un jour donné + décisions motivées |
| Backtest interactif | rejouer une stratégie, modifier θ, w_s, τ, comparer au Buy & Hold |
| Résultats | tableaux et galerie des graphiques |
 
L'interface utilise les **vrais agents et modèles** : son backtest retrouve exactement les chiffres du rapport.
 
**Depuis VS Code :** ouvrez `app.py` et cliquez sur ▶ *Run Python File* (ou tapez `python app.py`) : le script se relance
automatiquement avec Streamlit. Vous pouvez aussi utiliser l'onglet *Exécuter et déboguer* (F5) → « Interface Streamlit (app.py) »
(configuration fournie dans `.vscode/launch.json`).
 
## 2 bis. Voir les graphiques
 
Les scripts **enregistrent** toujours les graphiques dans `results/figures/*.png` (chaque fichier est signalé par
une ligne `[figure] ...` dans le terminal). Pour les **afficher** :
 
1. **Notebooks Jupyter (recommandé)** : `notebooks/01_Donnees_EDA.ipynb` … `07_Galerie_Figures.ipynb`.
   Ils sont déjà exécutés (graphiques visibles dès l'ouverture). Pour les relancer :
   `pip install jupyter` puis `jupyter notebook notebooks/` (ou VS Code) → *Run All*.
2. **Fenêtres matplotlib** : `python run_all.py --show` (fermez les fenêtres d'un script pour passer au suivant).
3. **Galerie** : `notebooks/07_Galerie_Figures.ipynb` affiche les 25 figures enregistrées.
## 3. Protocole anti-fuite (data leakage)
 
* Découpage **strictement chronologique** : entraînement ≤ 2012, validation 2013, test 2014-01 → 2016-06,
  test 2 2016-07 → 2020-03 (sans news, inclut le krach COVID-19).
* **Embargo** de 10 jours de bourse à la fin de l'entraînement (les labels regardent jusqu'à 10 j dans le futur).
* Normalisation (`StandardScaler`) ajustée **uniquement** sur l'entraînement.
* Les colonnes de labels (`fwd_*`, `y_*`) sont supprimées par le `MarketDataAgent` : aucun agent ne voit le futur.
* Un titre de presse du jour calendaire *d* n'est utilisé qu'au premier jour de bourse **strictement après** *d*.
* Les z-scores de sentiment sont calculés dans l'ordre chronologique avec le passé uniquement.
* Tous les choix (modèle, horizon, hyperparamètres, seuils) sont faits sur la **validation** ; le test n'est lu qu'à la fin.
* Exécution au cours de clôture du jour de décision, P&L à partir du lendemain, **frais de 10 pb** par transaction.
## 4. Résultats principaux (exécution réelle, reproductible — version v3)
 
| | Test 2014-01 → 2016-06 | | Test 2 2016-07 → 2020-03 | |
|---|---|---|---|---|
| Stratégie | Sharpe | Max DD | Sharpe | Max DD |
| Buy & Hold équipondéré | 1,20 | −19,4 % | 1,17 | −35,8 % |
| Technique seul (RNN) | 0,90 | −10,2 % | 1,47 | −20,8 % |
| Overlay risque seul | 1,03 | −11,3 % | 1,55 | −15,0 % |
| Swarm complet | 0,27 | −8,7 % | 1,41 | −10,1 % |
| *Swarm complet v2 (avant améliorations)* | *−0,33* | *−13,0 %* | *1,69* | *−8,8 %* |
 
*Le Swarm complet se comporte comme « Technique + Risque » : la validation 2013 a donné un poids nul au sentiment (w_s = 0).*
 
* Sentiment : Naive Bayes F1-macro **0,676** vs Transformer léger 0,647 ; NB ≥ Transformer (différence non robuste d'un environnement à l'autre) → NB retenu.
* Direction des prix : AUC test du RNN 0,483 / LSTM 0,489 (hasard = 0,5) : non prévisible.
* **Volatilité (amélioration v3)** : le RNN bat la persistance sur les 3 blocs (R² validation / test / test 2 : 0,03 / 0,15 / 0,42 contre −0,41 / −0,48 / 0,20) → utilisée pour la taille des positions.
* Risque : AUC test **0,62** (modèle sans sentiment) ; ajouter le sentiment la dégrade (ΔAUC −0,021).
* Améliorations v3 (choisies sur 2013, mais introduites après une première évaluation sur le test) : meilleures sur 2014-2016, un peu moins bonnes sur 2016-2020 ; intervalles de confiance des Sharpe largement chevauchants. Détails : rapport technique, section 11.5.
## 5. Arborescence
 
```
swarm_trading/
├── data/raw/            données brutes (stocks/, etfs/, news/) + SOURCES.md
├── data/processed/      panel de features, sentiment journalier, prédictions
├── src/
│   ├── config.py        TOUS les paramètres (périodes, hyperparamètres, coûts)
│   ├── utils.py         graines, logs, style des figures
│   ├── data/            loader.py (nettoyage) — features.py (indicateurs, labels, splits)
│   ├── models/          sentiment.py (NB, Transformer) — sequence.py (LSTM/RNN) — risk.py (LogReg)
│   ├── agents/          base.py (Message, MessageBus, Agent) + 6 agents + orchestrator.py
│   └── backtest/        metrics.py (Sharpe, Sortino, MaxDD, Calmar…)
├── scripts/             s01 … s06 + make_diagrams.py
├── models/              modèles entraînés (.pt, .joblib) + paramètres calibrés (.json)
├── results/             figures/ (PNG), tables/ (CSV/JSON), logs/
├── tests/               test_swarm.py
├── docs/                rapport (DOCX, PDF), présentation (PPTX), guide de soutenance
├── app.py               interface web Streamlit
├── run_all.py
└── requirements.txt
```
 
> Projet pédagogique : les résultats ne constituent pas un conseil en investissement.
 
## 6. Documents
- `docs/Rapport_Swarm_Trading.docx` / `.pdf` — rapport technique complet
- `docs/Presentation_Soutenance.pptx` — présentation (avec notes d'orateur)
- `docs/GUIDE_SOUTENANCE.md` — explications pédagogiques, rôle de chaque fichier, questions/réponses, scénario de démo
- `docs/build/` — générateurs : tous les chiffres sont lus dans `results/` (`make_docs.sh`)
 
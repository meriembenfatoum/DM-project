# Sources des données

Kaggle n'était pas accessible depuis l'environnement d'exécution (réseau filtré). Les fichiers ont donc été
récupérés depuis des **copies publiques sur GitHub des datasets Kaggle d'origine**, puis vérifiés
(empreinte MD5, taille, dates de début et de fin, nombre de lignes). Aucun fichier n'a été modifié.

## 1. Stock Market Dataset — Jackson Crow (Oleh Onyshchak), Kaggle
- Original : https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset
  (prix journaliers de tous les titres cotés au NASDAQ, récupérés via yfinance, jusqu'au **01/04/2020**)
- Copie utilisée : https://github.com/com-480-data-visualization/StocksWise (dossier `data/stocks`, `data/etfs`)
- Vérification : `AAPL.csv` = 1 084 653 octets (Kaggle annonce 1,09 MB) et MD5 `9300667e0abdada27b1e3b9c60c24294`
  **identique** à une seconde copie indépendante
  (https://github.com/kartiknikam199/Predictive-Analytics-for-Stock-Market-Movements-AAPL). Tous les fichiers
  se terminent le 2020-04-01 (date de fin du dataset Kaggle) avec les colonnes d'origine
  `Date,Open,High,Low,Close,Adj Close,Volume`.

| Fichier | MD5 | Période |
|---|---|---|
| stocks/AAPL.csv | 9300667e0abdada27b1e3b9c60c24294 | 1980-12-12 → 2020-04-01 |
| stocks/MSFT.csv | 29a52a412cc705a9d26700b9e7a8f17f | 1986-03-13 → 2020-04-01 |
| stocks/AMZN.csv | e726ca10cbe4986c71e9cb7c586e1bed | 1997-05-15 → 2020-04-01 |
| stocks/GOOG.csv | 8ff6bb7ee6a93a829fdf0eb951a9be3a | 2004-08-19 → 2020-04-01 |
| stocks/NVDA.csv | c55be5a88d0b4e64c462434454d106ab | 1999-01-22 → 2020-04-01 |
| stocks/INTC.csv | e2aa1f1deac079946099cb395a687ac1 | 1980-03-17 → 2020-04-01 |
| etfs/QQQ.csv    | 8def0c646c838b03e022fe198dafde4f | 1999-03-10 → 2020-04-01 |

## 2. News Headlines Sentiment — « Sentiment Analysis for Financial News » (Ankur Sinha), Kaggle
- Original : https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news
  (fichier `all-data.csv`, 4 846 phrases annotées positive / neutral / negative ; issu de la FinancialPhraseBank
  de Malo et al., 2014)
- Copies utilisées (3 copies indépendantes, MD5 identiques `d9114c7b61ca5ec5c9dfade55dbaba8f`, 672 006 octets =
  672,01 kB annoncés par Kaggle) :
  - https://github.com/isaaccs/sentiment-analysis-for-financial-news
  - https://github.com/achrafbalij/Sentiment-Analysis-on-Financial-News
  - https://github.com/dontmindifiduda/financial_statement_sentiment_analysis
- Rôle : **entraîner et évaluer** les modèles de sentiment (Naive Bayes, Transformer).

## 3. Titres datés — « Daily News for Stock Market Prediction » (Aaron7sun), Kaggle
- Original : https://www.kaggle.com/datasets/aaron7sun/stocknews
  (Top 25 des titres r/worldnews par jour, 2008-06-08 → 2016-07-01)
- Copies utilisées (2 copies indépendantes, MD5 identiques) :
  - https://github.com/victorchennn/StockMarket-Prediction (dossier `data/`)
  - https://github.com/jvpoulos/drnns-prediction (dossier `data/stocknews/`)
- `RedditNews.csv` MD5 `71224a5049427ae43605b9f9ba4191e0`
- Rôle : le corpus de la section 2 n'a **ni date ni ticker** ; il est impossible de l'aligner sur les prix.
  Ce second corpus fournit des titres **datés** auxquels l'agent applique le modèle entraîné en 2, afin de produire un
  indicateur de sentiment journalier utilisable sans fuite de données.

## Pourquoi pas d'autres sources ?
Le dataset « Daily Financial News for 6000+ Stocks » (Benzinga, titres par ticker) aurait été plus pertinent,
mais aucune copie fiable n'était accessible (fichiers de 150 à 380 Mo, non hébergés sur GitHub).
C'est une perspective d'amélioration (voir rapport, chapitre « Limites »).

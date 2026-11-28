"""
loader.py — Chargement et nettoyage des données brutes.

Fonctions :
    load_price(ticker)          : charge un CSV Jackson Crow, nettoie et renvoie un DataFrame indexé par date.
    load_universe(tickers)      : charge plusieurs tickers dans un dictionnaire.
    load_labelled_news()        : charge le corpus annoté « Sentiment Analysis for Financial News ».
    load_dated_headlines()      : charge les titres datés « Daily News for Stock Market Prediction ».
    clean_headline(text)        : supprime les artefacts b'...' et normalise un titre.
"""
from __future__ import annotations

import re
import pandas as pd

from src import config as C


def load_price(ticker: str, folder=None) -> pd.DataFrame:
    """Charge le CSV d'un ticker et applique les règles de nettoyage.

    Règles :
      1. parsing de la date + tri chronologique + suppression des doublons de dates ;
      2. suppression des lignes où un prix est manquant ou <= 0 ;
      3. suppression des jours à volume nul (marché fermé / donnée invalide) ;
      4. ajustement OHLC avec le facteur Adj Close / Close (dividendes + splits),
         pour que toutes les colonnes de prix soient cohérentes entre elles.
    """
    if folder is None:
        folder = C.ETF_DIR if ticker == C.BENCHMARK else C.STOCKS_DIR
    df = pd.read_csv(folder / f"{ticker}.csv", parse_dates=["Date"])
    df = df.sort_values("Date").drop_duplicates("Date").set_index("Date")
    n0 = len(df)
    price_cols = ["Open", "High", "Low", "Close", "Adj Close"]
    df = df.dropna(subset=price_cols)
    df = df[(df[price_cols] > 0).all(axis=1)]
    df = df[df["Volume"] > 0]
    factor = df["Adj Close"] / df["Close"]
    out = pd.DataFrame({
        "open": df["Open"] * factor,
        "high": df["High"] * factor,
        "low": df["Low"] * factor,
        "close": df["Adj Close"],
        "volume": df["Volume"].astype(float),
    })
    out.attrs["n_raw"] = n0
    out.attrs["n_removed"] = n0 - len(out)
    return out


def load_universe(tickers=None, with_benchmark=True) -> dict[str, pd.DataFrame]:
    tickers = list(tickers or C.TICKERS)
    if with_benchmark and C.BENCHMARK not in tickers:
        tickers.append(C.BENCHMARK)
    return {t: load_price(t) for t in tickers}


def load_labelled_news() -> pd.DataFrame:
    """Corpus FinancialPhraseBank (version Kaggle « all-data.csv »).

    Le fichier n'a pas d'en-tête et est encodé en latin-1. On supprime les
    phrases dupliquées (sinon une même phrase pourrait se retrouver dans le
    train ET le test => fuite d'information).
    """
    df = pd.read_csv(C.NEWS_LABELLED, header=None, names=["label", "text"], encoding="latin-1")
    df["text"] = df["text"].astype(str).str.strip()
    n0 = len(df)
    df = df.drop_duplicates("text").reset_index(drop=True)
    df.attrs["n_raw"] = n0
    df.attrs["n_dupes"] = n0 - len(df)
    return df


_BPREFIX = re.compile(r"""^b(['"])(.*)\1$""", re.S)


def clean_headline(text: str) -> str:
    """Nettoie un titre Reddit : retire le préfixe b'...' issu d'un export Python 2,
    les séquences d'échappement et les espaces multiples."""
    t = str(text).strip()
    m = _BPREFIX.match(t)
    if m:
        t = m.group(2)
    t = t.replace("\\'", "'").replace('\\"', '"').replace("\\n", " ")
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def load_dated_headlines() -> pd.DataFrame:
    """Titres datés (Top 25 r/worldnews par jour, 2008-06-08 → 2016-07-01)."""
    df = pd.read_csv(C.NEWS_DATED, parse_dates=["Date"])
    df["News"] = df["News"].map(clean_headline)
    df = df[df["News"].str.len() > 0]
    return df.rename(columns={"Date": "date", "News": "headline"}).sort_values("date").reset_index(drop=True)

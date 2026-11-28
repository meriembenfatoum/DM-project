"""
features.py — Feature engineering (indicateurs techniques) et construction des labels.

Principe anti-fuite : chaque feature à la date t n'utilise QUE des prix connus
à la clôture de t (fenêtres glissantes « vers le passé »). Seuls les LABELS
regardent le futur (t+1 ... t+h), et ils ne sont jamais donnés en entrée.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Relative Strength Index de Wilder (0-100)."""
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def technical_features(px: pd.DataFrame) -> pd.DataFrame:
    """Calcule les indicateurs techniques d'un actif."""
    c, h, l, v = px["close"], px["high"], px["low"], px["volume"]
    r = np.log(c).diff()
    f = pd.DataFrame(index=px.index)
    f["ret_1"] = r
    f["ret_5"] = np.log(c / c.shift(5))
    f["ret_20"] = np.log(c / c.shift(20))
    f["vol_20"] = r.rolling(20).std() * np.sqrt(C.TRADING_DAYS)
    f["vol_60"] = r.rolling(60).std() * np.sqrt(C.TRADING_DAYS)
    f["rsi_14"] = rsi(c, 14) / 100.0
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    sma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pos"] = (c - sma20) / (2 * sd20)                     # position dans les bandes de Bollinger
    f["dist_sma50"] = c / c.rolling(50).mean() - 1
    f["dist_sma200"] = c / c.rolling(200).mean() - 1
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr_14"] = tr.rolling(14).mean() / c
    lv = np.log(v)
    f["vol_z"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std()
    f["hl_range"] = (h - l) / c
    f["drawdown_252"] = c / c.rolling(252, min_periods=20).max() - 1
    f["close"] = c
    return f


def add_benchmark(f: pd.DataFrame, bench_f: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les features de régime de marché (QQQ) alignées sur les dates de l'actif."""
    b = bench_f[["ret_1", "ret_20", "vol_20", "dist_sma200"]].add_prefix("qqq_")
    return f.join(b, how="left")


def add_labels(f: pd.DataFrame) -> pd.DataFrame:
    """Labels (cibles) — utilisent le futur, ne servent JAMAIS de feature.

    y_up      : 1 si le rendement de t à t+1 est positif
    y_up_h    : 1 si le rendement de t à t+h est positif (h ∈ HORIZON_CANDIDATES) ; l'horizon
                utilisé par le LSTM/RNN (TECH_HORIZON) est choisi sur la validation
    fwd_ret_1 : rendement log de t à t+1 (utilisé par le backtest)
    y_logvol  : log de la volatilité réalisée des VOL_HORIZON prochains jours (cible du réseau de volatilité)
    y_risk    : 1 si le rendement de t à t+5 est inférieur à -1 écart-type
                (vol_20 ramenée à 5 jours) => « évènement de risque » (cible de la régression logistique)
    """
    c = f["close"]
    f = f.copy()
    f["fwd_ret_1"] = np.log(c.shift(-1) / c)
    f["y_up"] = (f["fwd_ret_1"] > 0).astype(float)
    fwd5 = np.log(c.shift(-C.RISK_HORIZON) / c)
    thr = -C.RISK_SIGMA_MULT * f["vol_20"] / np.sqrt(C.TRADING_DAYS) * np.sqrt(C.RISK_HORIZON)
    f["fwd_ret_5"] = fwd5
    f["y_risk"] = (fwd5 < thr).astype(float)
    f.loc[f["fwd_ret_1"].isna(), "y_up"] = np.nan
    for h in C.HORIZON_CANDIDATES:          # cibles à horizon h jours (sélection de l'horizon sur la validation)
        fh = np.log(c.shift(-h) / c)
        f[f"fwd_ret_{h}"] = fh
        f[f"y_up_{h}"] = (fh > 0).astype(float).where(fh.notna())
    f.loc[fwd5.isna(), "y_risk"] = np.nan
    # amélioration v3 — volatilité réalisée FUTURE (jours t+1 … t+VOL_HORIZON), annualisée, en log
    r = np.log(c).diff()
    fut_vol = r.rolling(C.VOL_HORIZON).std().shift(-C.VOL_HORIZON) * np.sqrt(C.TRADING_DAYS)
    f["y_logvol"] = np.log(fut_vol)
    return f


def build_panel(prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Construit le panel (date, ticker) de toutes les features + labels."""
    bench = technical_features(prices[C.BENCHMARK])
    frames = []
    for t in C.TICKERS:
        f = add_benchmark(technical_features(prices[t]), bench)
        f = add_labels(f)
        f["ticker"] = t
        frames.append(f)
    panel = pd.concat(frames).reset_index().rename(columns={"Date": "date", "index": "date"})
    return panel.sort_values(["date", "ticker"]).reset_index(drop=True)


def split_mask(dates: pd.Series, start: str | None, end: str | None) -> pd.Series:
    m = pd.Series(True, index=dates.index)
    if start:
        m &= dates >= pd.Timestamp(start)
    if end:
        m &= dates <= pd.Timestamp(end)
    return m


def train_mask_with_embargo(df: pd.DataFrame, start: str, end: str, embargo: int = C.EMBARGO_DAYS) -> pd.Series:
    """Masque du bloc d'entraînement en retirant les `embargo` derniers jours de bourse
    (leurs labels « regardent » dans la période de validation)."""
    m = split_mask(df["date"], start, end)
    last_dates = np.sort(df.loc[m, "date"].unique())[-embargo:]
    return m & ~df["date"].isin(last_dates)

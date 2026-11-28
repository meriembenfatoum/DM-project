"""
metrics.py — Indicateurs de performance d'une stratégie.

    rendement total, CAGR, volatilité annualisée, Sharpe, Sortino,
    Maximum Drawdown, Calmar, taux de jours gagnants, exposition moyenne, turnover.
Le taux sans risque est pris à 0 (taux directeurs US proches de 0 sur 2014-2016).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C


def perf_metrics(equity: pd.Series, exposure: pd.Series | None = None, turnover: pd.Series | None = None,
                 n_trades: int | None = None) -> dict:
    equity = equity.dropna()
    r = equity.pct_change().dropna()
    n = len(r)
    years = n / C.TRADING_DAYS
    total = equity.iloc[-1] / equity.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 else np.nan
    vol = r.std() * np.sqrt(C.TRADING_DAYS)
    sharpe = r.mean() / r.std() * np.sqrt(C.TRADING_DAYS) if r.std() > 0 else np.nan
    downside = r[r < 0].std() * np.sqrt(C.TRADING_DAYS)
    sortino = r.mean() * C.TRADING_DAYS / downside if downside > 0 else np.nan
    dd = equity / equity.cummax() - 1
    mdd = dd.min()
    out = {
        "Rendement total": total, "CAGR": cagr, "Volatilité ann.": vol, "Sharpe": sharpe,
        "Sortino": sortino, "Max Drawdown": mdd, "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "Jours gagnants": (r > 0).mean(),
    }
    if exposure is not None:
        out["Exposition moy."] = exposure.mean()
    if turnover is not None:
        out["Turnover ann."] = turnover.sum() / years if years > 0 else np.nan
    if n_trades is not None:
        out["Nb transactions"] = n_trades
    return out


def sharpe(equity: pd.Series) -> float:
    r = equity.pct_change().dropna()
    return float(r.mean() / r.std() * np.sqrt(C.TRADING_DAYS)) if r.std() > 0 else -np.inf

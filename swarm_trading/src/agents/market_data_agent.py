"""
MarketDataAgent — collecte et préparation des données de marché.

Responsabilités :
  * charger les CSV Jackson Crow, les nettoyer, calculer les indicateurs (via src.data) ;
  * à chaque `clock.tick` (jour t), publier pour chaque ticker un `market.snapshot`
    contenant UNIQUEMENT l'information connue à la clôture de t :
        - la ligne de features du jour,
        - la fenêtre des SEQ_LEN derniers jours (pour le LSTM),
        - le prix de clôture (pour la valorisation du portefeuille).
  Les colonnes de labels (fwd_ret_*, y_*) sont volontairement retirées : aucun agent
  ne peut voir le futur.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src.agents.base import Agent, T_TICK, T_MARKET
from src.data.features import build_panel
from src.data.loader import load_universe

def _is_forbidden(col: str) -> bool:
    """Toute colonne de label (futur) est interdite aux agents."""
    return col.startswith("fwd_") or col.startswith("y_")


class MarketDataAgent(Agent):
    name = "MarketDataAgent"
    subscriptions = (T_TICK,)

    def __init__(self, bus, panel: pd.DataFrame | None = None, tickers=None):
        super().__init__(bus)
        self.tickers = list(tickers or C.TICKERS)
        if panel is None:
            panel = build_panel(load_universe())
        safe = panel.drop(columns=[c for c in panel.columns if _is_forbidden(c)])
        self.cols = [c for c in safe.columns if c not in ("date", "ticker")]
        self._by_ticker = {t: g.set_index("date").sort_index() for t, g in safe.groupby("ticker")}
        self._arr = {t: g[self.cols].to_numpy(dtype=float) for t, g in self._by_ticker.items()}
        self._pos = {t: {d: i for i, d in enumerate(g.index)} for t, g in self._by_ticker.items()}
        self.tech_idx = [self.cols.index(f) for f in C.TECH_FEATURES]

    def trading_days(self, start, end):
        idx = self._by_ticker[self.tickers[0]].index
        for t in self.tickers[1:]:
            idx = idx.intersection(self._by_ticker[t].index)
        return idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]

    def on_message(self, msg):
        d = msg.date
        for t in self.tickers:
            i = self._pos[t].get(d)
            if i is None:
                continue
            row = dict(zip(self.cols, self._arr[t][i]))
            window = self._arr[t][max(0, i - C.SEQ_LEN + 1): i + 1][:, self.tech_idx]
            self.send(T_MARKET, d, {"features": row, "window": window, "close": row["close"]}, ticker=t)

"""
NewsSentimentAgent — analyse du sentiment des actualités.

Responsabilités :
  * posséder le modèle de sentiment retenu (Transformer léger ou Naive Bayes) ;
  * rattacher chaque titre daté à un jour de bourse SANS fuite :
        un titre publié le jour calendaire d n'est utilisable qu'au premier jour de bourse
        STRICTEMENT postérieur à d (décalage d'au moins 1 jour, NEWS_LAG_DAYS) ;
  * à chaque `clock.tick`, publier `news.sentiment` avec :
        sent_mean       = moyenne de P(positif) - P(négatif) sur les titres du jour,
        sent_neg_share  = part des titres classés négatifs,
        sent_z          = z-score de sent_mean sur les 60 dernières observations (passé uniquement),
        available       = False si aucun titre (ex. après juillet 2016).
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from src.agents.base import Agent, T_TICK, T_SENT

WINDOW = 60


class NewsSentimentAgent(Agent):
    name = "NewsSentimentAgent"
    subscriptions = (T_TICK,)

    def __init__(self, bus, model, headlines: pd.DataFrame, trading_days: pd.DatetimeIndex, model_name="model"):
        super().__init__(bus)
        self.model, self.model_name = model, model_name
        td = np.asarray(pd.DatetimeIndex(trading_days).sort_values())
        pos = np.searchsorted(td, headlines["date"].values, side="right")   # 1er jour de bourse > date du titre
        ok = pos < len(td)
        h = headlines.loc[ok].copy()
        h["trade_date"] = td[pos[ok]]
        self._groups = {d: g["headline"].tolist() for d, g in h.groupby("trade_date")}
        self._days = pd.DatetimeIndex(td)
        self._next = 0                   # prochain jour à calculer (ordre chronologique strict)
        self._hist = deque(maxlen=WINDOW)
        self._cache: dict[pd.Timestamp, dict] = {}

    def _score_day(self, d):
        texts = self._groups.get(pd.Timestamp(d))
        if not texts:
            return {"available": False, "n_headlines": 0, "sent_mean": np.nan, "sent_neg_share": np.nan,
                    "sent_z": np.nan, "top_negative": None, "top_positive": None}
        P = self.model.predict_proba(texts)          # colonnes : neg, neu, pos
        s = P[:, 2] - P[:, 0]
        mean = float(s.mean())
        hist = np.array(self._hist) if len(self._hist) >= 20 else None
        z = float((mean - hist.mean()) / (hist.std() + 1e-9)) if hist is not None else 0.0
        self._hist.append(mean)
        return {"available": True, "n_headlines": len(texts), "sent_mean": mean,
                "sent_neg_share": float((P.argmax(1) == 0).mean()), "sent_z": float(np.clip(z, -4, 4)),
                "top_negative": texts[int(s.argmin())], "top_positive": texts[int(s.argmax())]}

    def compute(self, d):
        """Renvoie les features de sentiment du jour d. Les jours sont toujours évalués dans
        l'ordre chronologique : le z-score de d ne dépend que des jours < d (causalité)."""
        d = pd.Timestamp(d)
        if d not in self._cache:
            idx = self._days.searchsorted(d)
            while self._next <= min(idx, len(self._days) - 1):
                day = self._days[self._next]
                self._cache[day] = self._score_day(day)
                self._next += 1
            if d not in self._cache:      # date hors calendrier
                return {"available": False, "n_headlines": 0, "sent_mean": np.nan, "sent_neg_share": np.nan, "sent_z": np.nan}
        return self._cache[d]

    def precompute(self, trading_days) -> pd.DataFrame:
        """Même code que pendant la simulation (aucune différence entraînement / production)."""
        rows = [{"date": d, **self.compute(d)} for d in trading_days]
        return pd.DataFrame(rows)

    def on_message(self, msg):
        self.send(T_SENT, msg.date, dict(self.compute(msg.date), model=self.model_name))

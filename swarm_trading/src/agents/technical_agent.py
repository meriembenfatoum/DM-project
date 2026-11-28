"""
TechnicalAnalysisAgent — analyse technique et prédiction par LSTM (ou RNN).

Responsabilités :
  * recevoir `market.snapshot` (fenêtre des 30 derniers jours d'indicateurs) ;
  * normaliser avec le StandardScaler appris sur l'ENTRAÎNEMENT uniquement ;
  * faire voter l'ensemble de réseaux (3 graines) => p_up = moyenne, désaccord = écart-type ;
  * convertir p_up en score standardisé : tech_score = (p_up - μ_val) / σ_val
    (μ, σ mesurés sur la période de validation) ;
  * (amélioration v3) prédire la volatilité des 10 prochains jours avec un second ensemble LSTM/RNN
    et la transmettre dans `signal.technical` (lue par l'agent de risque) ;
  * publier `signal.technical`.
"""
from __future__ import annotations

import numpy as np
import torch

from src import config as C
from src.agents.base import Agent, T_MARKET, T_TECH


class TechnicalAnalysisAgent(Agent):
    name = "TechnicalAnalysisAgent"
    subscriptions = (T_MARKET,)

    def __init__(self, bus, models, scaler, calib: dict, cell="lstm", cache: dict | None = None,
                 vol_models=None, vol_scale=None):
        """vol_models (amélioration v3) : réseaux LSTM/RNN de régression qui prédisent la volatilité des
        10 prochains jours ; vol_scale = (moyenne, écart-type) de la cible log-vol sur l'entraînement."""
        super().__init__(bus)
        self.models, self.scaler, self.cell = models, scaler, cell
        self.vol_models, self.vol_scale = vol_models or [], vol_scale
        self.cache = cache if cache is not None else {}   # mémoïsation (date, ticker) -> prédiction
        self.mu, self.sd = calib["mu"], calib["sd"]
        for m in self.models:
            m.eval()

    @torch.no_grad()
    def predict(self, window: np.ndarray):
        if window.shape[0] < C.SEQ_LEN or np.isnan(window).any():
            return None
        x = np.clip(self.scaler.transform(window), -6, 6).astype(np.float32)
        x = torch.from_numpy(x).unsqueeze(0)
        ps = np.array([torch.sigmoid(m(x)).item() for m in self.models])
        vol = None
        if self.vol_models:
            lv = np.mean([m(x).item() for m in self.vol_models]) * self.vol_scale[1] + self.vol_scale[0]
            vol = float(np.exp(lv))                     # volatilité annualisée prévue
        return float(ps.mean()), float(ps.std()), vol

    def on_message(self, msg):
        key = (msg.date, msg.ticker, bool(self.vol_models))
        if key not in self.cache:
            self.cache[key] = self.predict(msg.payload["window"])
        out = self.cache[key]
        if out is None:
            payload = {"ready": False}
        else:
            p, disagreement, vol = out
            payload = {"ready": True, "p_up": p, "disagreement": disagreement,
                       "tech_score": float(np.clip((p - self.mu) / (self.sd + 1e-9), -4, 4)), "model": self.cell,
                       "vol_forecast": vol}
        self.send(T_TECH, msg.date, payload, ticker=msg.ticker)

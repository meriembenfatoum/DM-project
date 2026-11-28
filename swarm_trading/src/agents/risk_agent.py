"""
RiskManagementAgent — évaluation et filtrage du risque.

Responsabilités :
  1. Risque « marché » par actif : régression logistique => p_risk = P(forte baisse sur 5 j).
     Deux variantes entraînées : avec features de sentiment et sans. La variante avec
     sentiment n'est utilisée que si (a) la validation l'a jugée meilleure et (b) l'agent de
     sentiment signale available=True ; sinon repli automatique sur la variante sans news.
  2. Dimensionnement des positions (volatility targeting) :
        cap = MAX_WEIGHT × min(1, TARGET_VOL / vol)    où vol = volatilité PRÉVUE par l'agent technique
        (amélioration v3, si la validation l'a retenue) ou, à défaut, la volatilité passée vol_20
     => on investit moins dans un titre quand il devient plus volatil.
  3. Risque « portefeuille » (boucle de rétroaction) : l'agent écoute `portfolio.state` ;
     si le drawdown dépasse PORTFOLIO_DD_BRAKE, il applique un frein (exposition × 0,5).
  4. Publication de `risk.assessment` : p_risk, niveau, veto, cap, frein, explication.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from src import config as C
from src.agents.base import Agent, T_MARKET, T_SENT, T_PORT, T_RISK, T_TECH

SENT_FEATS = ("sent_mean", "sent_z", "sent_neg_share")


class RiskManagementAgent(Agent):
    name = "RiskManagementAgent"
    subscriptions = (T_MARKET, T_SENT, T_PORT, T_TECH)

    def __init__(self, bus, model_sent, model_nosent, tau: float, use_sent_model: bool = False, tau_nonews=None,
                 level_thresholds=(0.17, 0.20), use_vol_forecast=False):
        """use_vol_forecast (amélioration v3) : dimensionner avec la volatilité PRÉVUE par l'agent technique
        (message signal.technical) au lieu de la volatilité passée vol_20."""
        """level_thresholds : seuils (modéré, élevé) = 80e et 95e centiles de p_risk sur la validation.
        Le NIVEAU est informatif ; seul le VETO (p_risk ≥ τ) bloque une décision."""
        """use_sent_model : utiliser la variante « avec sentiment » quand des news existent.
        La valeur par défaut est fixée par la validation (voir models/risk_meta.json)."""
        super().__init__(bus)
        self.m_sent, self.m_nosent, self.tau = model_sent, model_nosent, tau
        self.use_sent_model = use_sent_model
        self.tau_nonews = tau if tau_nonews is None else tau_nonews
        self.lv_mod, self.lv_high = level_thresholds
        self._snap = defaultdict(dict)   # date -> ticker -> features
        self._tech = defaultdict(dict)   # date -> ticker -> volatilité prévue (agent technique)
        self.use_vol_forecast = use_vol_forecast
        self._sent = {}                  # date -> payload
        self.drawdown = 0.0
        self.brake = 1.0

    # -- réception ----------------------------------------------------------------
    def on_message(self, msg):
        if msg.topic == T_PORT:
            self.drawdown = msg.payload["drawdown"]
            self.brake = 0.5 if self.drawdown <= -C.PORTFOLIO_DD_BRAKE else 1.0
            return
        if msg.topic == T_TECH:
            if not self.use_vol_forecast:
                return
            self._tech[msg.date][msg.ticker] = msg.payload.get("vol_forecast")
        elif msg.topic == T_MARKET:
            self._snap[msg.date][msg.ticker] = msg.payload["features"]
        elif msg.topic == T_SENT:
            self._sent[msg.date] = msg.payload
        self._try_assess(msg.date)

    def _try_assess(self, d):
        if d not in self._sent or d not in self._snap:
            return
        s = self._sent[d]
        for t, f in list(self._snap[d].items()):
            if self.use_vol_forecast and t not in self._tech[d]:
                continue                     # on attend la prévision de volatilité de l'agent technique
            self._assess(d, t, f, s, self._tech[d].get(t))
            self._snap[d].pop(t)
        if not self._snap[d]:
            self._snap.pop(d); self._tech.pop(d, None)
        # nettoyage de la mémoire
        for old in [k for k in self._sent if k < d]:
            self._sent.pop(old)

    # -- évaluation -----------------------------------------------------------------
    def _assess(self, d, ticker, f, s, vol_fc=None):
        tau = self.tau if s.get("available") else self.tau_nonews
        use_sent = bool(s.get("available")) and self.use_sent_model
        model = self.m_sent if use_sent else self.m_nosent
        row = {**f, **({k: s[k] for k in SENT_FEATS} if use_sent else {})}
        x = np.array([row.get(k, np.nan) for k in model.features], dtype=float)
        if np.isnan(x).any():
            p, expl = np.nan, []
        else:
            p = float(model.predict_proba(x.reshape(1, -1))[0])
            expl = model.explain(x)[:3]
        vol = vol_fc if (self.use_vol_forecast and vol_fc) else f.get("vol_20", np.nan)
        cap = C.MAX_WEIGHT * (min(1.0, C.TARGET_VOL / vol) if vol and vol > 0 else 1.0)
        level = "inconnu" if np.isnan(p) else ("élevé" if p >= self.lv_high else ("modéré" if p >= self.lv_mod else "faible"))
        self.send(T_RISK, d, {
            "p_risk": p, "level": level, "veto": bool(not np.isnan(p) and p >= tau), "tau": tau,
            "cap": float(cap * self.brake), "brake": self.brake, "vol_used": float(vol) if vol else None,
            "vol_source": "prévision LSTM/RNN" if (self.use_vol_forecast and vol_fc) else "vol_20 passée", "portfolio_dd": self.drawdown,
            "model": "logreg+sentiment" if use_sent else "logreg(no-news)", "top_factors": expl,
        }, ticker=ticker)

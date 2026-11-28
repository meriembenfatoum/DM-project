"""
DecisionAgent — fusion des signaux et décision finale BUY / SELL / HOLD.

Il attend, pour chaque (jour, ticker), les trois avis : technique, sentiment, risque.
Règle de fusion (paramètres θ, w_s, τ calibrés sur la VALIDATION 2013) :

    score = tech_score + w_s × sent_z               (sent_z = 0 si pas de news)
    veto  = p_risk ≥ τ                               (filtre de l'agent de risque)

    si pas en position et score > θ et pas de veto  -> BUY  (poids = cap fourni par le risque)
    si en position et (veto, ou score < -θ et détenu depuis ≥ min_hold jours) -> SELL (poids = 0)
    si en position et |poids − cap| > 25 % du cap   -> BUY/SELL partiel (redimensionnement demandé par le risque)
    sinon                                            -> HOLD

Stratégie long/flat (pas de vente à découvert) : SELL = sortie de position.
Les drapeaux use_sentiment / use_risk permettent les études d'ablation ;
mode="buy_hold" donne la stratégie de référence ; mode="risk_overlay" isole l'apport de
l'agent de risque (toujours investi, sauf veto, avec dimensionnement par la volatilité).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from src import config as C
from src.agents.base import Agent, T_TECH, T_SENT, T_RISK, T_PORT, T_ORDER


class DecisionAgent(Agent):
    name = "DecisionAgent"
    subscriptions = (T_TECH, T_SENT, T_RISK, T_PORT)

    def __init__(self, bus, theta=0.0, w_sent=0.0, use_sentiment=True, use_risk=True, mode="swarm", tickers=None,
                 theta_nonews=None, min_hold=1):
        """theta_nonews : seuil utilisé les jours SANS news (le score n'a alors plus la même échelle).
        Par défaut = theta. Les deux sont calibrés sur la validation 2013."""
        super().__init__(bus)
        self.theta, self.w_sent = theta, w_sent
        self.theta_nonews = theta if theta_nonews is None else theta_nonews
        self.min_hold = int(min_hold)          # amélioration v3 : garder une position au moins min_hold jours
        self._days_held: dict[str, int] = {}
        self.use_sentiment, self.use_risk, self.mode = use_sentiment, use_risk, mode
        self.n_tickers = len(tickers or C.TICKERS)
        self._tech = defaultdict(dict)
        self._risk = defaultdict(dict)
        self._sent = {}
        self.weights: dict[str, float] = {}
        self.decisions = []

    def on_message(self, msg):
        d = msg.date
        if msg.topic == T_PORT:
            self.weights = msg.payload["weights"]
            return
        if msg.topic == T_TECH:
            self._tech[d][msg.ticker] = msg.payload
        elif msg.topic == T_RISK:
            self._risk[d][msg.ticker] = msg.payload
        elif msg.topic == T_SENT:
            self._sent[d] = msg.payload
        if d in self._sent:
            for t in list(self._tech[d]):
                if t in self._risk[d]:
                    self._decide(d, t, self._tech[d].pop(t), self._risk[d].pop(t), self._sent[d])

    def _decide(self, d, t, tech, risk, sent):
        held = self.weights.get(t, 0.0) > 1e-9
        self._days_held[t] = self._days_held.get(t, 0) + 1 if held else 0
        if self.mode == "buy_hold":
            action, target, score, why = ("BUY", C.MAX_WEIGHT, np.nan, "référence buy & hold") if not held else ("HOLD", None, np.nan, "")
        elif self.mode == "risk_overlay":
            # « toujours investi » sauf veto du risque ; taille = cap (volatility targeting)
            veto, cap = risk["veto"], risk["cap"]
            score = np.nan
            cur = self.weights.get(t, 0.0)
            if not held and not veto:
                action, target = "BUY", cap
            elif held and veto:
                action, target = "SELL", 0.0
            elif held and abs(cur - cap) > C.REBAL_BAND * cap:
                action, target = ("BUY" if cap > cur else "SELL"), cap
            else:
                action, target = "HOLD", None
            why = f"overlay risque : p_risk={risk['p_risk']:.2f} ({risk['level']}){' VETO' if veto else ''}, cap={cap:.3f}"
        elif not tech.get("ready"):
            action, target, score, why = "HOLD", None, np.nan, "fenêtre technique incomplète"
        else:
            news = bool(self.use_sentiment and sent.get("available"))
            s_sent = sent["sent_z"] if news else 0.0
            w = self.w_sent if news else 0.0
            theta = self.theta if news else self.theta_nonews        # régime « avec news » / « sans news »
            score = tech["tech_score"] + w * s_sent
            veto = self.use_risk and risk["veto"]
            cap = risk["cap"] if self.use_risk else C.MAX_WEIGHT
            cur = self.weights.get(t, 0.0)
            if not held and score > theta and not veto:
                action, target = "BUY", cap
            elif held and (veto or (score < -theta and self._days_held[t] >= self.min_hold)):
                # un veto du risque est prioritaire ; sinon on respecte la durée minimale de détention
                action, target = "SELL", 0.0
            elif held and self.use_risk and abs(cur - cap) > C.REBAL_BAND * cap:
                # redimensionnement demandé par l'agent de risque (volatility targeting)
                action, target = ("BUY" if cap > cur else "SELL"), cap
            else:
                action, target = "HOLD", None
            why = (f"tech={tech['tech_score']:+.2f} (p_up={tech['p_up']:.3f}), "
                   f"sent_z={s_sent:+.2f}×{w}, score={score:+.2f} vs θ={theta}, détenu {self._days_held[t]} j (min {self.min_hold}){'' if news else ' (régime sans news)'}, "
                   f"p_risk={risk['p_risk']:.2f} ({risk['level']}){' VETO' if veto else ''}, cap={cap:.3f}")
        rec = {"date": d, "ticker": t, "action": action, "target": target, "score": score,
               "p_up": tech.get("p_up"), "p_risk": risk.get("p_risk"), "sent_z": sent.get("sent_z"), "why": why}
        self.decisions.append(rec)
        self.send(T_ORDER, d, rec, ticker=t)

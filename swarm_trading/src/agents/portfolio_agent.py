"""
PortfolioAgent — exécution des ordres et comptabilité (agent d'exécution / backtest).

Convention temporelle (sans regard vers le futur) :
  * au tick du jour t, il réévalue les positions avec la clôture de t (mark-to-market) ;
  * il reçoit les ordres décidés avec l'information de t ;
  * à `clock.eod`, il exécute au prix de clôture de t, en payant COST_BPS sur le montant échangé ;
  * le gain/perte de ces positions n'apparaît qu'au tick suivant (t+1).
Il publie ensuite `portfolio.state` (valeur, drawdown, poids), lu par l'agent de risque
et l'agent de décision le jour suivant : c'est la boucle de rétroaction du swarm.
"""
from __future__ import annotations

from src import config as C
from src.agents.base import Agent, T_MARKET, T_ORDER, T_EOD, T_PORT


class PortfolioAgent(Agent):
    name = "PortfolioAgent"
    subscriptions = (T_MARKET, T_ORDER, T_EOD)

    def __init__(self, bus, capital=C.INITIAL_CAPITAL, cost_bps=C.COST_BPS):
        super().__init__(bus)
        self.cash, self.cost = capital, cost_bps / 1e4
        self.pos: dict[str, float] = {}        # valeur en $ de chaque position
        self.last_close: dict[str, float] = {}
        self.orders: dict[str, float] = {}
        self.peak = capital
        self.history, self.trades = [], []

    @property
    def equity(self):
        return self.cash + sum(self.pos.values())

    def on_message(self, msg):
        if msg.topic == T_MARKET:
            t, c = msg.ticker, msg.payload["close"]
            if t in self.pos and t in self.last_close:
                self.pos[t] *= c / self.last_close[t]
            self.last_close[t] = c
        elif msg.topic == T_ORDER:
            if msg.payload["target"] is not None:
                self.orders[msg.ticker] = msg.payload["target"]
        elif msg.topic == T_EOD:
            self._execute(msg.date)

    def _execute(self, d):
        eq = self.equity
        turnover = 0.0
        for t, w in self.orders.items():
            cur = self.pos.get(t, 0.0)
            trade = w * eq - cur
            if abs(trade) < 1e-6:
                continue
            fee = abs(trade) * self.cost
            self.cash -= trade + fee
            self.pos[t] = cur + trade
            turnover += abs(trade)
            self.trades.append({"date": d, "ticker": t, "side": "BUY" if trade > 0 else "SELL",
                                "amount": trade, "fee": fee, "target_w": w})
            if self.pos[t] < 1e-6:
                self.pos.pop(t)
        self.orders.clear()
        eq = self.equity
        self.peak = max(self.peak, eq)
        dd = eq / self.peak - 1
        weights = {t: v / eq for t, v in self.pos.items()}
        self.history.append({"date": d, "equity": eq, "cash": self.cash, "exposure": sum(weights.values()),
                             "drawdown": dd, "turnover": turnover / eq, "n_positions": len(weights)})
        self.send(T_PORT, d, {"equity": eq, "drawdown": dd, "weights": weights})

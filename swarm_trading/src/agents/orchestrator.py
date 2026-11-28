"""
orchestrator.py — Assemble le swarm et cadence la simulation jour par jour.

    SwarmArtifacts : regroupe les modèles entraînés (chargés depuis /models).
    build_swarm()  : crée le bus + les 6 agents et les connecte.
    Swarm.run()    : pour chaque jour de bourse t : publie clock.tick puis clock.eod.

Diagramme des flux (un jour t) :

    Orchestrateur --tick--> MarketDataAgent --market.snapshot--> TechnicalAnalysisAgent --signal.technical--+
                 \\                         \\-> RiskManagementAgent --risk.assessment-------------------+--> DecisionAgent --decision.order--> PortfolioAgent
                  \\--tick--> NewsSentimentAgent --news.sentiment--> RiskManagementAgent, DecisionAgent   |
    PortfolioAgent --portfolio.state (fin de journée)--> RiskManagementAgent, DecisionAgent (jour t+1) <---+
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass

import joblib
import pandas as pd
import torch

from src import config as C
from src.agents.base import MessageBus, T_TICK, T_EOD
from src.agents.decision_agent import DecisionAgent
from src.agents.market_data_agent import MarketDataAgent
from src.agents.portfolio_agent import PortfolioAgent
from src.agents.risk_agent import RiskManagementAgent
from src.agents.sentiment_agent import NewsSentimentAgent
from src.agents.technical_agent import TechnicalAnalysisAgent
from src.backtest.metrics import perf_metrics
from src.models.sequence import SeqClassifier
from src.models.sentiment import TransformerSentiment


@dataclass
class SwarmArtifacts:
    panel: pd.DataFrame
    headlines: pd.DataFrame
    tech_models: list
    tech_scaler: object
    tech_calib: dict
    tech_cell: str
    sent_model: object
    sent_name: str
    risk_sent: object
    risk_nosent: object
    params: dict
    vol_models: list = None
    vol_scale: tuple = None

    @classmethod
    def load(cls, cell=None):
        """Charge tous les modèles entraînés. `cell` = "lstm" ou "rnn" (par défaut : celui retenu sur la validation)."""
        from src.data.loader import load_dated_headlines
        panel = pd.read_parquet(C.DATA_PROC / "panel.parquet")
        meta = json.loads((C.MODELS_DIR / "technical_meta.json").read_text(encoding="utf-8"))
        cell = cell or meta["selected_cell"]
        models = []
        for s in C.SEEDS:
            m = SeqClassifier(len(C.TECH_FEATURES), cell)
            m.load_state_dict(torch.load(C.MODELS_DIR / f"{cell}_seed{s}.pt"))
            models.append(m)
        sent_info = json.loads((C.MODELS_DIR / "sentiment_selected.json").read_text(encoding="utf-8"))
        if sent_info["selected"] == "transformer":
            sent = TransformerSentiment.load(C.MODELS_DIR / "sentiment_transformer.pt")
        else:
            sent = joblib.load(C.MODELS_DIR / "sentiment_nb.joblib")
        params = json.loads((C.MODELS_DIR / "decision_params.json").read_text(encoding="utf-8")) if (C.MODELS_DIR / "decision_params.json").exists() else {}
        # amélioration v3 : réseau de prévision de volatilité (si entraîné et retenu sur la validation)
        vol_models, vol_scale, use_vol = [], None, False
        vm_path = C.MODELS_DIR / "volatility_meta.json"
        if vm_path.exists():
            vm = json.loads(vm_path.read_text(encoding="utf-8"))
            use_vol = vm["use_vol_forecast"]
            if use_vol:
                for sd in C.SEEDS:
                    m = SeqClassifier(len(C.TECH_FEATURES), vm["selected_cell"])
                    m.load_state_dict(torch.load(C.MODELS_DIR / f"vol_{vm['selected_cell']}_seed{sd}.pt"))
                    m.eval(); vol_models.append(m)
                vol_scale = (vm["y_mu"], vm["y_sd"])
        params["use_vol_forecast"] = use_vol
        rmeta = json.loads((C.MODELS_DIR / "risk_meta.json").read_text(encoding="utf-8"))
        params.setdefault("use_sent_in_risk", rmeta.get("use_sent_in_risk", False))
        q = rmeta["tau_candidates"]           # quantiles 70/80/90/95 % de p_risk (validation)
        params["risk_levels"] = (q[1], q[3])
        return cls(panel, load_dated_headlines(), models, joblib.load(C.MODELS_DIR / "tech_scaler.joblib"),
                   meta[cell]["calib"], cell, sent, sent_info["selected"],
                   joblib.load(C.MODELS_DIR / "risk_logreg_sent.joblib"),
                   joblib.load(C.MODELS_DIR / "risk_logreg_nosent.joblib"), params, vol_models, vol_scale)


class Swarm:
    def __init__(self, art: SwarmArtifacts, theta=0.0, w_sent=0.0, tau=1.01, use_sentiment=True,
                 use_risk=True, mode="swarm", record=False, record_filter=None, sentiment_agent=None,
                 tech_cache=None, use_sent_in_risk=None, theta_nonews=None, tau_nonews=None,
                 min_hold=1, use_vol_forecast=None):
        self.bus = MessageBus(record=record, record_filter=record_filter)
        self.market = MarketDataAgent(self.bus, art.panel)
        days_all = self.market.trading_days(art.panel["date"].min(), art.panel["date"].max())
        if sentiment_agent is None:
            self.sentiment = NewsSentimentAgent(self.bus, art.sent_model, art.headlines, days_all, art.sent_name)
        else:  # réutilise le cache de scores d'un agent existant (accélère les recherches de paramètres)
            self.sentiment = sentiment_agent
            self.sentiment.bus = self.bus
            self.bus.subscribe(T_TICK, self.sentiment.on_message)
        if use_vol_forecast is None:
            use_vol_forecast = art.params.get("use_vol_forecast", False)
        self.technical = TechnicalAnalysisAgent(self.bus, art.tech_models, art.tech_scaler, art.tech_calib, art.tech_cell, tech_cache,
                                                art.vol_models if use_vol_forecast else None, art.vol_scale)
        if use_sent_in_risk is None:
            use_sent_in_risk = art.params.get("use_sent_in_risk", False)
        self.risk = RiskManagementAgent(self.bus, art.risk_sent, art.risk_nosent, tau, use_sent_in_risk, tau_nonews,
                                        art.params.get("risk_levels", (0.17, 0.20)), use_vol_forecast)
        self.decision = DecisionAgent(self.bus, theta, w_sent, use_sentiment, use_risk, mode, theta_nonews=theta_nonews,
                                      min_hold=min_hold)
        self.portfolio = PortfolioAgent(self.bus)

    def run(self, start, end):
        days = self.market.trading_days(start, end)
        for d in days:
            self.bus.publish(T_TICK, "Orchestrator", d)
            self.bus.publish(T_EOD, "Orchestrator", d)
        hist = pd.DataFrame(self.portfolio.history).set_index("date")
        return hist

    def summary(self, hist):
        return perf_metrics(hist["equity"], hist["exposure"], hist["turnover"], len(self.portfolio.trades))

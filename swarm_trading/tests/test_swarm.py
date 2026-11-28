"""
Tests automatiques (pytest) : communication, absence de fuite de données, comptabilité.

Lancer :  python -m pytest -q tests/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.agents.base import Agent, MessageBus, T_MARKET, T_ORDER, T_EOD
from src.agents.market_data_agent import MarketDataAgent
from src.agents.portfolio_agent import PortfolioAgent
from src.agents.sentiment_agent import NewsSentimentAgent
from src.data.features import technical_features, build_panel, train_mask_with_embargo
from src.data.loader import load_price, load_universe, clean_headline


# --------------------------------------------------------------------------- bus
class Echo(Agent):
    name = "echo"
    subscriptions = ("ping",)

    def __init__(self, bus, log):
        super().__init__(bus)
        self.log = log

    def on_message(self, msg):
        self.log.append(("echo", msg.payload["n"]))
        if msg.payload["n"] < 3:
            self.send("ping", msg.date, {"n": msg.payload["n"] + 1})


def test_bus_fifo_and_nested_publish():
    bus, log = MessageBus(record=True), []
    Echo(bus, log)
    bus.publish("ping", "test", "2015-01-02", {"n": 1})
    assert log == [("echo", 1), ("echo", 2), ("echo", 3)]
    assert [m.msg_id for m in bus.log] == [1, 2, 3]
    assert bus.stats["ping"] == 3


# --------------------------------------------------------------------------- fuite de données
def test_features_are_causal():
    """Les features à la date t doivent être identiques si l'on supprime toutes les données après t."""
    px = load_price("AAPL")
    full = technical_features(px)
    for d in ["2010-06-15", "2014-03-03", "2016-01-20"]:
        trunc = technical_features(px.loc[:d])
        a = full.loc[d].drop("close")
        b = trunc.loc[d].drop("close")
        assert np.allclose(a.values, b.values, equal_nan=True), d


def test_market_snapshot_has_no_labels():
    panel = build_panel(load_universe())
    bus = MessageBus(record=True)
    mda = MarketDataAgent(bus, panel)
    assert not any(c.startswith(("fwd_", "y_")) for c in mda.cols)
    bus.publish("clock.tick", "test", "2015-03-02")
    snaps = [m for m in bus.log if m.topic == T_MARKET]
    assert len(snaps) == len(C.TICKERS)
    assert not any(k.startswith(("fwd_", "y_")) for k in snaps[0].payload["features"])
    assert snaps[0].payload["window"].shape == (C.SEQ_LEN, len(C.TECH_FEATURES))


def test_headlines_lagged_strictly():
    """Un titre du jour calendaire d n'est utilisé qu'à un jour de bourse strictement postérieur."""
    days = pd.DatetimeIndex(["2015-01-02", "2015-01-05", "2015-01-06"])
    hd = pd.DataFrame({"date": pd.to_datetime(["2015-01-02", "2015-01-03", "2015-01-04", "2015-01-05"]),
                       "headline": ["a", "b", "c", "d"]})

    class Dummy:
        def predict_proba(self, texts):
            return np.tile([0.2, 0.5, 0.3], (len(texts), 1))

    ag = NewsSentimentAgent(MessageBus(), Dummy(), hd, days)
    assert pd.Timestamp("2015-01-02") not in ag._groups                 # le titre du 02/01 n'est pas utilisé le 02/01
    assert ag._groups[pd.Timestamp("2015-01-05")] == ["a", "b", "c"]  # vendredi + week-end -> lundi
    assert ag._groups[pd.Timestamp("2015-01-06")] == ["d"]


def test_chronological_splits_and_embargo():
    assert pd.Timestamp(C.TRAIN_END) < pd.Timestamp(C.VAL_START) < pd.Timestamp(C.VAL_END) < pd.Timestamp(C.TEST_START)
    assert pd.Timestamp(C.TEST_END) < pd.Timestamp(C.OOS2_START)
    panel = build_panel(load_universe())
    m = train_mask_with_embargo(panel, C.LSTM_TRAIN_START, C.TRAIN_END)
    last_train = panel.loc[m, "date"].max()
    gap = panel[(panel.date > last_train) & (panel.date <= C.TRAIN_END)].date.nunique()
    assert gap == C.EMBARGO_DAYS


def test_clean_headline():
    assert clean_headline("b'Hello world'") == "Hello world"
    assert clean_headline('b"It\\\'s here"') == "It's here"


# --------------------------------------------------------------------------- comptabilité
def test_portfolio_costs_and_mark_to_market():
    bus = MessageBus()
    pf = PortfolioAgent(bus, capital=1000.0, cost_bps=10)
    d1, d2 = pd.Timestamp("2015-01-02"), pd.Timestamp("2015-01-05")
    bus.publish(T_MARKET, "t", d1, {"close": 100.0}, ticker="AAA")
    bus.publish(T_ORDER, "t", d1, {"target": 0.5}, ticker="AAA")
    bus.publish(T_EOD, "t", d1)
    assert pf.equity == pytest.approx(1000 - 500 * 0.001)       # frais = 10 pb sur 500 $
    bus.publish(T_MARKET, "t", d2, {"close": 110.0}, ticker="AAA")
    assert pf.pos["AAA"] == pytest.approx(550.0)               # +10 % sur la position

"""
base.py — Infrastructure de communication du swarm.

Architecture « blackboard / publish-subscribe » :
  * un `Message` est un objet immuable (sujet, émetteur, date, ticker, contenu) ;
  * le `MessageBus` route chaque message vers tous les agents abonnés au sujet ;
  * les agents ne s'appellent JAMAIS directement : ils ne connaissent que le bus.
    On peut donc remplacer / désactiver un agent sans modifier les autres.

Le bus est synchrone et déterministe (file FIFO) : un message publié pendant le
traitement d'un autre est mis en file et traité ensuite. Cela rend la simulation
reproductible et permet d'enregistrer une trace complète des échanges.
"""
from __future__ import annotations

import itertools
from collections import defaultdict, deque, Counter
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd


@dataclass(frozen=True)
class Message:
    topic: str
    sender: str
    date: pd.Timestamp
    payload: dict = field(default_factory=dict)
    ticker: str | None = None
    msg_id: int = 0


class MessageBus:
    def __init__(self, record: bool = False, record_filter: Callable[[Message], bool] | None = None):
        self._subs: dict[str, list[Callable[[Message], None]]] = defaultdict(list)
        self._queue: deque[Message] = deque()
        self._ids = itertools.count(1)
        self._dispatching = False
        self.record = record
        self.record_filter = record_filter
        self.log: list[Message] = []
        self.stats = Counter()

    def subscribe(self, topic: str, handler: Callable[[Message], None]):
        self._subs[topic].append(handler)

    def publish(self, topic, sender, date, payload=None, ticker=None):
        msg = Message(topic, sender, pd.Timestamp(date), payload or {}, ticker, next(self._ids))
        self._queue.append(msg)
        self.stats[topic] += 1
        if self.record and (self.record_filter is None or self.record_filter(msg)):
            self.log.append(msg)
        if not self._dispatching:          # le premier publieur déclenche la distribution
            self._dispatch()
        return msg

    def _dispatch(self):
        self._dispatching = True
        try:
            while self._queue:
                msg = self._queue.popleft()
                for h in self._subs.get(msg.topic, []):
                    h(msg)
        finally:
            self._dispatching = False

    def topology(self) -> dict[str, list[str]]:
        """Qui écoute quoi (pour le rapport / la démo)."""
        return {t: [getattr(h, "__self__", h).name for h in hs] for t, hs in self._subs.items()}


class Agent:
    """Classe de base : un agent possède un nom, une référence au bus, un état interne,
    s'abonne à des sujets et publie des messages."""

    name = "agent"
    subscriptions: tuple[str, ...] = ()

    def __init__(self, bus: MessageBus):
        self.bus = bus
        for topic in self.subscriptions:
            bus.subscribe(topic, self.on_message)

    def send(self, topic, date, payload=None, ticker=None):
        return self.bus.publish(topic, self.name, date, payload, ticker)

    def on_message(self, msg: Message):  # à surcharger
        raise NotImplementedError


# Sujets (topics) utilisés par le swarm -------------------------------------------------
T_TICK = "clock.tick"                 # Orchestrateur -> tous : nouveau jour de bourse (clôture)
T_EOD = "clock.eod"                   # Orchestrateur -> Portefeuille : fin de journée, exécuter les ordres
T_MARKET = "market.snapshot"          # MarketData -> Technique, Risque, Décision, Portefeuille
T_SENT = "news.sentiment"             # Sentiment -> Risque, Décision
T_TECH = "signal.technical"           # Technique -> Décision
T_RISK = "risk.assessment"            # Risque -> Décision
T_ORDER = "decision.order"            # Décision -> Portefeuille
T_PORT = "portfolio.state"            # Portefeuille -> Risque (boucle de rétroaction)

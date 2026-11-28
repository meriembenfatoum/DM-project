"""
Étape 6 — Démonstration commentée du swarm (utilisable en soutenance).

Exemple :
    python scripts/s06_demo.py                       # 24/08/2015 (« lundi noir » du krach chinois), AAPL
    python scripts/s06_demo.py --date 2016-06-24 --ticker MSFT     # lendemain du Brexit
    python scripts/s06_demo.py --date 2020-03-16 --ticker NVDA     # krach COVID-19 (sans news)

Ce script :
  1. charge les modèles entraînés et les paramètres calibrés ;
  2. affiche la topologie du bus (qui écoute quoi) ;
  3. simule le swarm depuis le début du mois jusqu'à la date demandée ;
  4. affiche TOUS les messages échangés ce jour-là pour le ticker choisi, puis la décision motivée ;
  5. écrit la trace dans results/logs/demo_<date>_<ticker>.md
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from src import config as C
from src.agents.orchestrator import Swarm, SwarmArtifacts


def fmt(v):
    if isinstance(v, float):
        return "nan" if np.isnan(v) else f"{v:.4f}"
    if isinstance(v, np.ndarray):
        return f"<fenêtre {v.shape[0]}×{v.shape[1]}>"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {fmt(x)}" for k, x in list(v.items())[:8]) + (", …}" if len(v) > 8 else "}")
    if isinstance(v, list):
        return "[" + ", ".join(fmt(x) for x in v) + "]"
    if isinstance(v, tuple):
        return "(" + ", ".join(fmt(x) for x in v) + ")"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2015-08-24")
    ap.add_argument("--ticker", default="AAPL")
    args = ap.parse_args()
    d = pd.Timestamp(args.date)
    art = SwarmArtifacts.load()
    p = dict(art.params["Swarm complet"])
    out = []
    say = lambda s="": (print(s), out.append(s))

    sw = Swarm(art, **p, record=True,
               record_filter=lambda m: m.date == d and (m.ticker in (None, args.ticker)))
    say(f"# Démonstration du swarm — {d.date()} — {args.ticker}\n")
    say(f"Modèles : technique = {art.tech_cell.upper()} (ensemble de {len(art.tech_models)}), sentiment = {art.sent_name}, "
        f"risque = régression logistique ; paramètres de décision (calibrés sur 2013) : {p}\n")
    say("## Topologie du bus (sujet -> agents abonnés)")
    for topic, agents in sw.bus.topology().items():
        say(f"- `{topic}` -> {', '.join(agents)}")
    start = d.replace(day=1) - pd.Timedelta(days=10)
    hist = sw.run(start, d)
    if d not in hist.index:
        say(f"\n{d.date()} n'est pas un jour de bourse."); return
    say(f"\n## Messages échangés le {d.date()} (ticker {args.ticker} + messages globaux), dans l'ordre de traitement")
    for m in sw.bus.log:
        pl = {k: v for k, v in m.payload.items() if k not in ("features",)}
        if m.topic == "market.snapshot":
            f = m.payload["features"]
            pl = {"close": f["close"], "ret_1": f["ret_1"], "vol_20": f["vol_20"], "rsi_14": f["rsi_14"], "window": m.payload["window"]}
        if m.topic == "portfolio.state":
            pl = {"equity": m.payload["equity"], "drawdown": m.payload["drawdown"], "n_positions": len(m.payload["weights"])}
        say(f"{m.msg_id:>6} | {m.sender:<22} -> {m.topic:<18} | {fmt(pl)}")
    dec = [x for x in sw.decision.decisions if x["date"] == d and x["ticker"] == args.ticker][0]
    say(f"\n## Décision finale pour {args.ticker} : **{dec['action']}**" + (f" (poids cible {dec['target']:.3f})" if dec["target"] is not None else ""))
    say(f"Justification : {dec['why']}")
    all_dec = pd.DataFrame([x for x in sw.decision.decisions if x["date"] == d])[["ticker", "action", "target", "score", "p_up", "p_risk"]]
    say("\n## Décisions du jour pour tout l'univers\n")
    say(all_dec.round(4).to_string(index=False))
    h = hist.loc[d]
    say(f"\nPortefeuille en fin de journée : valeur = {h.equity:,.0f} $, exposition = {h.exposure:.1%}, drawdown = {h.drawdown:.2%}")
    path = C.LOG_DIR / f"demo_{d.date()}_{args.ticker}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"\nTrace enregistrée : {path}")


if __name__ == "__main__":
    main()

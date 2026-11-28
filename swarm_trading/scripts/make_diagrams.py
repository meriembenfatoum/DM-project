"""
make_diagrams.py — Génère les diagrammes d'architecture utilisés dans le rapport et la soutenance.
    results/figures/arch_01_architecture.png : agents + topics du bus
    results/figures/arch_02_sequence.png     : diagramme de séquence d'une journée de bourse
    results/figures/arch_03_pipeline.png     : pipeline de réalisation et découpage temporel
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import SHOW, in_notebook   # choisit le backend (inline / fenêtres / fichiers)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from src import config as C

def done(fig):
    if in_notebook():
        from IPython.display import display
        display(fig); plt.close(fig)
    elif not SHOW:
        plt.close(fig)


BLUE, RED, GOLD, TEAL, GREEN, PURPLE, DARK = "#2E5A88", "#D1495B", "#EDAE49", "#00798C", "#66A182", "#8D6A9F", "#30343F"


def box(ax, x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="none", alpha=0.95))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", color="white", fontsize=8)


def arrow(ax, p, q, label="", color=DARK, rad=0.0, lx=0, ly=0, fs=7.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.4, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=fs, color=color, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.6))


# ------------------------------------------------------------------ 1. architecture
fig, ax = plt.subplots(figsize=(12, 7.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 7.4); ax.axis("off")
ax.add_patch(FancyBboxPatch((0.2, 3.05), 11.6, 0.55, boxstyle="round,pad=0.02", fc="#EEF2F7", ec=BLUE, lw=1.2))
ax.text(6, 3.33, "MessageBus  (publish / subscribe, file FIFO déterministe, journal des messages)", ha="center", va="center", fontsize=10, color=BLUE, fontweight="bold")
box(ax, 0.3, 5.6, 2.4, 1.2, "Orchestrateur", "horloge : clock.tick / clock.eod", DARK)
box(ax, 3.2, 5.6, 2.6, 1.2, "MarketDataAgent", "CSV Jackson Crow → features", BLUE)
box(ax, 6.3, 5.6, 2.6, 1.2, "NewsSentimentAgent", "Naive Bayes / Transformer", GOLD)
box(ax, 9.3, 5.6, 2.4, 1.2, "Sources", "prix + titres datés", "#7f8c8d")
box(ax, 0.3, 0.6, 2.6, 1.3, "TechnicalAnalysisAgent", "RNN / LSTM (ensemble ×3)", TEAL)
box(ax, 3.3, 0.6, 2.6, 1.3, "RiskManagementAgent", "rég. logistique + vol targeting", RED)
box(ax, 6.3, 0.6, 2.6, 1.3, "DecisionAgent", "fusion → BUY / SELL / HOLD", GREEN)
box(ax, 9.3, 0.6, 2.4, 1.3, "PortfolioAgent", "exécution, coûts, P&L", PURPLE)
for x, lab in [(1.5, "tick, eod"), (4.5, "market.snapshot"), (7.6, "news.sentiment")]:
    arrow(ax, (x, 5.6), (x, 3.62), lab, ly=0.15)
arrow(ax, (10.5, 5.6), (8.95, 6.2), "", color="#7f8c8d"); arrow(ax, (10.5, 5.9), (5.85, 6.55), "", color="#7f8c8d", rad=0.15)
for x, lab in [(1.6, "← market.snapshot\n→ signal.technical (p_up, vol.)"), (4.6, "← snapshot, sentiment, technique,\nportfolio → risk.assessment"),
               (7.6, "← technique, risque, sentiment\n→ decision.order"), (10.5, "← orders, snapshot, eod\n→ portfolio.state")]:
    arrow(ax, (x - 0.25, 3.05), (x - 0.25, 1.92), "", color=DARK)
    arrow(ax, (x + 0.25, 1.92), (x + 0.25, 3.05), "", color=DARK)
    ax.text(x, 2.48, lab, ha="center", va="center", fontsize=7.2, bbox=dict(fc="white", ec="#cccccc", pad=2))
ax.text(6, 7.15, "Architecture du swarm : 6 agents spécialisés qui ne communiquent QUE par messages", ha="center", fontsize=13, fontweight="bold")
ax.text(6, 0.18, "Boucle de rétroaction : portfolio.state (fin du jour t) → RiskManagementAgent & DecisionAgent (jour t+1) : frein si drawdown > 15 %",
        ha="center", fontsize=8.5, color=PURPLE, style="italic")
fig.savefig(C.FIG_DIR / "arch_01_architecture.png", dpi=150, bbox_inches="tight"); done(fig)

# ------------------------------------------------------------------ 2. séquence
actors = ["Orchestrateur", "MarketData", "Sentiment", "Technique", "Risque", "Décision", "Portefeuille"]
cols = [DARK, BLUE, GOLD, TEAL, RED, GREEN, PURPLE]
fig, ax = plt.subplots(figsize=(12, 7.5))
X = {a: 0.9 + i * 1.7 for i, a in enumerate(actors)}
ax.set_xlim(0, 12.4); ax.set_ylim(0, 10.6); ax.axis("off")
for a, c in zip(actors, cols):
    ax.add_patch(FancyBboxPatch((X[a] - 0.7, 9.6), 1.4, 0.6, boxstyle="round,pad=0.02", fc=c, ec="none"))
    ax.text(X[a], 9.9, a, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.plot([X[a], X[a]], [0.3, 9.6], color=c, lw=1, ls="--", alpha=0.6)
steps = [("Orchestrateur", ["MarketData", "Sentiment"], "1. clock.tick (jour t)"),
         ("MarketData", ["Technique", "Risque", "Portefeuille"], "2. market.snapshot ×6 (features ≤ t, fenêtre 30 j)"),
         ("Sentiment", ["Risque", "Décision"], "3. news.sentiment (titres ≤ t−1)"),
         ("Technique", ["Risque", "Décision"], "4. signal.technical (p_up, tech_score, volatilité prévue)"),
         ("Risque", ["Décision"], "5. risk.assessment (p_risk, veto, cap)"),
         ("Décision", ["Portefeuille"], "6. decision.order (BUY/SELL/HOLD + justification)"),
         ("Orchestrateur", ["Portefeuille"], "7. clock.eod → exécution au cours de clôture, frais 10 pb"),
         ("Portefeuille", ["Risque", "Décision"], "8. portfolio.state (valeur, drawdown, poids) → utilisé à t+1")]
y = 9.0
for src, dsts, lab in steps:
    for d in dsts:
        ax.annotate("", xy=(X[d], y), xytext=(X[src], y), arrowprops=dict(arrowstyle="-|>", color=cols[actors.index(src)], lw=1.5))
    xm = (X[src] + max(X[d] for d in dsts)) / 2 if max(X[d] for d in dsts) > X[src] else (X[src] + min(X[d] for d in dsts)) / 2
    ax.text(xm, y + 0.22, lab, ha="center", fontsize=8.3, bbox=dict(fc="white", ec="none", pad=0.5))
    y -= 1.1
ax.text(6.2, 10.45, "Diagramme de séquence — traitement d'une journée de bourse", ha="center", fontsize=13, fontweight="bold")
fig.savefig(C.FIG_DIR / "arch_02_sequence.png", dpi=150, bbox_inches="tight"); done(fig)

# ------------------------------------------------------------------ 3. pipeline + chronologie
fig, axes = plt.subplots(2, 1, figsize=(12, 5.6), gridspec_kw={"height_ratios": [1.2, 1]})
ax = axes[0]; ax.set_xlim(0, 12); ax.set_ylim(0, 2); ax.axis("off")
stages = [("s01", "Données\n+ EDA", BLUE), ("s02", "Sentiment\nNB vs Transformer", GOLD), ("s03", "Technique\nLSTM vs RNN", TEAL),
          ("s04", "Risque\nrég. logistique", RED), ("s05", "Calibration 2013\n+ backtests", GREEN), ("s06", "Démo\n(trace)", PURPLE)]
for i, (k, lab, c) in enumerate(stages):
    x = 0.2 + i * 2
    ax.add_patch(FancyBboxPatch((x, 0.45), 1.6, 1.1, boxstyle="round,pad=0.02", fc=c, ec="none"))
    ax.text(x + 0.8, 1.22, k, ha="center", color="white", fontsize=10, fontweight="bold")
    ax.text(x + 0.8, 0.8, lab, ha="center", va="center", color="white", fontsize=8.3)
    if i < 5:
        ax.annotate("", xy=(x + 2.0, 1.0), xytext=(x + 1.62, 1.0), arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.5))
ax.set_title("Pipeline de réalisation (python run_all.py)", fontweight="bold")
ax = axes[1]
import pandas as pd
spans = [("Entraînement LSTM/RNN", C.LSTM_TRAIN_START, C.TRAIN_END, TEAL, 3), ("Entraînement risque (news)", C.NEWS_START, C.TRAIN_END, RED, 2),
         ("Validation (calibration)", C.VAL_START, C.VAL_END, GOLD, 1.5), ("Test (avec news)", C.TEST_START, C.TEST_END, BLUE, 1.5),
         ("Test 2 (sans news, COVID)", C.OOS2_START, C.OOS2_END, PURPLE, 1.5)]
for i, (lab, a, b, c, _) in enumerate(spans):
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    ax.barh(i, (b - a).days, left=a, color=c, height=0.6)
    ax.text(a + (b - a) / 2, i, lab, ha="center", va="center", color="white", fontsize=8, fontweight="bold")
ax.axvspan(pd.Timestamp("2008-06-08"), pd.Timestamp("2016-07-01"), color="#bbbbbb", alpha=0.25)
ax.text(pd.Timestamp("2012-07-01"), 4.55, "titres de presse datés disponibles (2008-06 → 2016-07)", ha="center", fontsize=8, color="#555555")
ax.set_yticks([]); ax.invert_yaxis(); ax.set_ylim(4.8, -0.6)
ax.set_title("Découpage strictement chronologique (embargo de 10 jours en fin d'entraînement)", fontweight="bold")
fig.tight_layout()
fig.savefig(C.FIG_DIR / "arch_03_pipeline.png", dpi=150, bbox_inches="tight"); done(fig)
print("diagrammes générés")

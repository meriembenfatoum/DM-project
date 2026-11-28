"""
config.py — Configuration centrale du projet « Swarm de Trading Quantitatif ».

Toutes les constantes (chemins, univers d'actifs, découpage chronologique,
hyperparamètres) sont regroupées ici afin que chaque script et chaque agent
utilise exactement les mêmes valeurs. Modifier une valeur ici suffit pour
relancer toute l'expérience de façon cohérente.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"
TAB_DIR = RESULTS / "tables"
LOG_DIR = RESULTS / "logs"

for _d in (DATA_PROC, MODELS_DIR, FIG_DIR, TAB_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

STOCKS_DIR = DATA_RAW / "stocks"          # Stock Market Dataset (Jackson Crow)
ETF_DIR = DATA_RAW / "etfs"
NEWS_LABELLED = DATA_RAW / "news" / "all-data.csv"     # Sentiment Analysis for Financial News (Kaggle)
NEWS_DATED = DATA_RAW / "news" / "RedditNews.csv"      # Daily News for Stock Market Prediction (Kaggle)

# ---------------------------------------------------------------------------
# Univers d'investissement
# ---------------------------------------------------------------------------
TICKERS = ["AAPL", "MSFT", "AMZN", "GOOG", "NVDA", "INTC"]
BENCHMARK = "QQQ"            # ETF Nasdaq-100, utilisé comme indicateur de régime de marché

# ---------------------------------------------------------------------------
# Découpage CHRONOLOGIQUE (aucun mélange aléatoire => pas de data leakage)
# ---------------------------------------------------------------------------
LSTM_TRAIN_START = "2005-01-01"   # le LSTM n'utilise pas les news : il peut apprendre sur un historique plus long
NEWS_START = "2008-08-08"         # premier jour des titres datés
TRAIN_END = "2012-12-31"
VAL_START, VAL_END = "2013-01-01", "2013-12-31"
TEST_START, TEST_END = "2014-01-01", "2016-06-30"   # période principale (news disponibles)
# Période hors échantillon supplémentaire SANS news (robustesse, inclut le krach COVID-19)
OOS2_START, OOS2_END = "2016-07-01", "2020-03-31"
EMBARGO_DAYS = 10  # jours retirés à la fin de chaque bloc d'entraînement (>= horizon max des labels)

# ---------------------------------------------------------------------------
# Agent d'analyse technique (LSTM / RNN)
# ---------------------------------------------------------------------------
SEQ_LEN = 30
HORIZON_CANDIDATES = [1, 5, 10]   # horizons testés (jours) ; choix sur la validation uniquement
TECH_HORIZON = 5                  # horizon retenu (mis à jour après la sélection, voir s03)
VOL_HORIZON = 10                  # amélioration v3 : le LSTM/RNN prédit la volatilité réalisée des 10 prochains jours
TECH_FEATURES = [
    "ret_1", "ret_5", "ret_20", "vol_20", "rsi_14", "macd_hist", "bb_pos",
    "dist_sma50", "dist_sma200", "atr_14", "vol_z", "hl_range", "qqq_ret_1", "qqq_ret_20",
]
LSTM_HIDDEN = 32
LSTM_LAYERS = 1
DROPOUT = 0.2
LR = 1e-3
EPOCHS = 40
BATCH = 256
PATIENCE = 6
SEEDS = [11, 22, 33]          # ensemble de 3 graines => résultats plus stables

# ---------------------------------------------------------------------------
# Agent de sentiment
# ---------------------------------------------------------------------------
SENT_TEST_SIZE = 0.2
TRANSFORMER = dict(d_model=64, n_heads=4, n_layers=2, ff=128, max_len=64,
                   vocab_min_freq=2, epochs=30, lr=5e-4, batch=64, dropout=0.1)
NEWS_LAG_DAYS = 1   # les titres du jour J ne sont utilisés qu'à la clôture du jour J+1

# ---------------------------------------------------------------------------
# Agent de risque (régression logistique)
# ---------------------------------------------------------------------------
RISK_HORIZON = 5        # horizon (jours) de l'évènement de risque
RISK_SIGMA_MULT = 1.0   # perte > 1 écart-type sur 5 jours => évènement « risqué »
RISK_FEATURES = [
    "vol_20", "vol_60", "atr_14", "dist_sma200", "drawdown_252", "rsi_14", "ret_5", "ret_20",
    "vol_z", "qqq_vol_20", "qqq_dist_sma200", "qqq_ret_20", "sent_mean", "sent_z", "sent_neg_share",
]

# ---------------------------------------------------------------------------
# Gestion de portefeuille / backtest
# ---------------------------------------------------------------------------
INITIAL_CAPITAL = 100_000.0
COST_BPS = 10            # coût de transaction (commission + slippage) : 10 points de base par côté
TARGET_VOL = 0.15        # volatilité annuelle cible par position (volatility targeting)
MAX_WEIGHT = 1.0 / len(TICKERS)   # poids maximal par actif
PORTFOLIO_DD_BRAKE = 0.15         # si drawdown du portefeuille > 15 % => exposition divisée par 2
MIN_HOLD_GRID = [1, 5, 10]        # amélioration v3 : durée minimale de détention (jours), choisie sur la validation
REBAL_BAND = 0.25                 # redimensionnement si |poids actuel − cap| > 25 % du cap (évite les micro-ordres)
TRADING_DAYS = 252

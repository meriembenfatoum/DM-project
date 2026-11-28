"""
run_all.py — Exécute tout le pipeline de bout en bout (≈ 5 minutes sur CPU).

    python run_all.py            # toutes les étapes
    python run_all.py --from 4   # reprendre à l'étape 4
    python run_all.py --show     # afficher aussi les graphiques dans des fenêtres (fermez-les pour continuer)
Les graphiques sont toujours enregistrés dans results/figures/. Pour les voir directement,
le plus simple est d'ouvrir les notebooks du dossier notebooks/.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

STEPS = [
    ("s01_prepare_eda.py", "Préparation des données + EDA"),
    ("s02_train_sentiment.py", "Agent de sentiment (Naive Bayes vs Transformer)"),
    ("s03_train_technical.py", "Agent technique (LSTM vs RNN)"),
    ("s03b_train_volatility.py", "Amélioration v3 : prévision de volatilité par LSTM/RNN"),
    ("s04_train_risk.py", "Agent de risque (régression logistique)"),
    ("s05_backtest.py", "Calibration + backtest du swarm"),
    ("make_diagrams.py", "Diagrammes d'architecture"),
    ("s06_demo.py", "Démonstration (3 scénarios)"),
]
DEMOS = [["--date", "2015-08-24", "--ticker", "AAPL"], ["--date", "2016-06-24", "--ticker", "MSFT"], ["--date", "2020-03-16", "--ticker", "NVDA"]]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--show", action="store_true", help="ouvrir les graphiques à l'écran")
    a = ap.parse_args()
    root = Path(__file__).resolve().parent
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "SWARM_SHOW": "1" if a.show else "0"}
    for i, (script, label) in enumerate(STEPS, 1):
        if i < a.start:
            continue
        print(f"\n{'=' * 70}\nÉtape {i} — {label}\n{'=' * 70}", flush=True)
        t0 = time.time()
        arg_sets = DEMOS if script == "s06_demo.py" else [[]]
        for extra in arg_sets:
            r = subprocess.run([sys.executable, "-W", "ignore", str(root / "scripts" / script), *extra], cwd=root, env=env,
                               stdout=subprocess.DEVNULL if script == "s06_demo.py" else None)
            if r.returncode != 0:
                break
        if r.returncode != 0:
            sys.exit(f"Échec à l'étape {i} ({script})")
        print(f"-> terminé en {time.time() - t0:.0f}s")
    print("\nPipeline complet terminé. Résultats : results/  — modèles : models/")

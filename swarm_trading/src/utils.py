"""utils.py — Fonctions transverses : journalisation, graine aléatoire, style des figures, sauvegarde."""
from __future__ import annotations

import json
import random
import time

import atexit
import os
import sys

import matplotlib


def in_notebook() -> bool:
    """Vrai si le code tourne dans Jupyter / IPython (affichage inline possible)."""
    try:
        from IPython import get_ipython
        return get_ipython() is not None and "IPKernelApp" in get_ipython().config
    except Exception:
        return False


# Mode d'affichage des graphiques :
#   - dans un notebook Jupyter      -> affichés directement sous la cellule (inline)
#   - SWARM_SHOW=1 (python run_all.py --show) -> fenêtres matplotlib à la fin de chaque script
#   - sinon                          -> uniquement enregistrés dans results/figures/*.png
SHOW = in_notebook() or os.environ.get("SWARM_SHOW", "0") == "1"
if not SHOW:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

# console Windows : forcer l'UTF-8 pour les caractères accentués et les flèches
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

if SHOW and not in_notebook():
    atexit.register(plt.show)   # toutes les figures du script s'ouvrent à la fin
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from src import config as C

PALETTE = ["#2E5A88", "#D1495B", "#EDAE49", "#00798C", "#66A182", "#8D6A9F", "#30343F"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_plots():
    sns.set_theme(style="whitegrid", context="notebook", palette=PALETTE)
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
                         "axes.titleweight": "bold", "axes.titlesize": 12})


def savefig(fig, name):
    path = C.FIG_DIR / f"{name}.png"
    fig.savefig(path)
    print(f"[figure] {path}")
    if in_notebook():
        from IPython.display import display
        display(fig)
        plt.close(fig)
    elif not SHOW:
        plt.close(fig)
    return path


class Logger:
    def __init__(self, name):
        self.path = C.LOG_DIR / f"{name}.log"
        self.path.write_text("", encoding="utf-8")
        self.t0 = time.time()

    def __call__(self, *msg):
        line = f"[{time.time() - self.t0:7.1f}s] " + " ".join(str(m) for m in msg)
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, (pd.Timestamp,)):
            return str(o.date())
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=conv), encoding="utf-8")


def save_table(df: pd.DataFrame, name: str, index=True):
    df.to_csv(C.TAB_DIR / f"{name}.csv", index=index)
    return df

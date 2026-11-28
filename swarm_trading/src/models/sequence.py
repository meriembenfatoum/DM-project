"""
sequence.py — Modèles récurrents (LSTM et RNN simple) pour les séries temporelles de prix.

Tâche : à partir d'une fenêtre des SEQ_LEN derniers jours d'indicateurs techniques,
estimer P(rendement du lendemain > 0).

Fonctions principales :
    make_sequences(panel, mask, scaler)  : fabrique les tenseurs (N, SEQ_LEN, F) sans fuite.
    SeqClassifier                        : réseau LSTM ou RNN + tête linéaire.
    train_seq_model(...)                 : entraînement avec early stopping sur la validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from src import config as C


class SeqClassifier(nn.Module):
    def __init__(self, n_features, cell="lstm", hidden=C.LSTM_HIDDEN, layers=C.LSTM_LAYERS, dropout=C.DROPOUT):
        super().__init__()
        rnn_cls = {"lstm": nn.LSTM, "rnn": nn.RNN, "gru": nn.GRU}[cell]
        kw = dict(nonlinearity="tanh") if cell == "rnn" else {}
        self.rnn = rnn_cls(n_features, hidden, layers, batch_first=True, **kw)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)   # dernier pas de temps -> logit


def make_sequences(panel: pd.DataFrame, mask: pd.Series, scaler, features=C.TECH_FEATURES, label="y_up"):
    """Construit les séquences glissantes pour chaque ticker.

    La séquence associée à la date t contient les features des jours t-SEQ_LEN+1 ... t
    (toutes connues à la clôture de t). Le label est y_up(t) = 1[r(t->t+1) > 0].
    `mask` sélectionne les dates CIBLES ; les jours précédents servent de contexte
    (ce contexte est du passé, donc autorisé).
    """
    Xs, ys, keys = [], [], []
    for t, g in panel.groupby("ticker", sort=False):
        g = g.sort_values("date")
        F = scaler.transform(g[features].values).astype(np.float32)
        F = np.nan_to_num(np.clip(F, -6, 6))
        valid = g[features].notna().all(1).values
        m = mask.loc[g.index].values
        lab = g[label].values
        for i in range(C.SEQ_LEN - 1, len(g)):
            if not m[i] or not valid[i - C.SEQ_LEN + 1:i + 1].all():
                continue
            Xs.append(F[i - C.SEQ_LEN + 1:i + 1])
            ys.append(lab[i])
            keys.append((g["date"].iloc[i], t))
    X = torch.tensor(np.stack(Xs))
    y = torch.tensor(np.asarray(ys, dtype=np.float32))
    return X, y, pd.MultiIndex.from_tuples(keys, names=["date", "ticker"])


def train_seq_model(cell, Xtr, ytr, Xva, yva, seed, log=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SeqClassifier(Xtr.shape[-1], cell)
    opt = torch.optim.Adam(model.parameters(), lr=C.LR, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, wait, hist = np.inf, None, 0, []
    ytr_ok = ~torch.isnan(ytr)
    Xtr, ytr = Xtr[ytr_ok], ytr[ytr_ok]
    for ep in range(C.EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(Xtr), C.BATCH):
            idx = perm[i:i + C.BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        p = predict_proba(model, Xva)
        vl = float(loss_fn(torch.logit(torch.tensor(p).clamp(1e-6, 1 - 1e-6)), yva).item())
        try:
            auc = roc_auc_score(yva.numpy(), p)
        except ValueError:
            auc = float("nan")
        hist.append({"epoch": ep + 1, "train_loss": tot / len(Xtr), "val_loss": vl, "val_auc": auc})
        if log:
            log(f"[{cell}|seed={seed}] epoch {ep+1:02d} train_loss={tot/len(Xtr):.4f} val_loss={vl:.4f} val_auc={auc:.4f}")
        if vl < best - 1e-5:
            best, wait = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= C.PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def predict_proba(model, X):
    model.eval()
    return torch.cat([torch.sigmoid(model(X[i:i + 4096])) for i in range(0, len(X), 4096)]).numpy()


def train_seq_regressor(cell, Xtr, ytr, Xva, yva, seed, log=None):
    """Amélioration v3 : même réseau (LSTM/RNN) entraîné en RÉGRESSION (erreur quadratique) pour prédire
    la volatilité future standardisée. Arrêt anticipé sur l'erreur de validation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SeqClassifier(Xtr.shape[-1], cell)
    opt = torch.optim.Adam(model.parameters(), lr=C.LR, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    ok = ~torch.isnan(ytr)
    Xtr, ytr = Xtr[ok], ytr[ok]
    okv = ~torch.isnan(yva)
    Xva, yva = Xva[okv], yva[okv]
    best, best_state, wait, hist = np.inf, None, 0, []
    for ep in range(C.EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(Xtr), C.BATCH):
            idx = perm[i:i + C.BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(model(Xva), yva).item())
        hist.append({"epoch": ep + 1, "train_loss": tot / len(Xtr), "val_loss": vl})
        if vl < best - 1e-5:
            best, wait = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= C.PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def predict_reg(model, X):
    model.eval()
    return torch.cat([model(X[i:i + 4096]) for i in range(0, len(X), 4096)]).numpy()

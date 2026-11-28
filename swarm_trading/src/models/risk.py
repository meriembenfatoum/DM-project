"""
risk.py — Modèle de filtrage du risque par régression logistique.

Cible : y_risk(t) = 1 si le rendement des 5 prochains jours est inférieur à
-1 écart-type (volatilité 20 j ramenée à 5 jours). Le modèle estime donc
P(« forte baisse imminente » | conditions de marché et de sentiment à t).

Pourquoi la régression logistique ?
  * sortie = une probabilité directement utilisable comme seuil de veto ;
  * coefficients interprétables (on peut expliquer à un gérant POURQUOI le risque monte) ;
  * peu de paramètres => robuste sur des données financières bruitées.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class RiskFilter:
    def __init__(self, features: list[str]):
        self.features = list(features)
        self.pipe = None

    def fit(self, Xtr, ytr, Xva, yva, Cs=(0.001, 0.01, 0.1, 1.0, 10.0)):
        """Choix de la régularisation C sur la VALIDATION chronologique (AUC)."""
        best = (-1, None)
        self.search_ = []
        for c in Cs:
            p = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=c, max_iter=2000))])
            p.fit(Xtr, ytr)
            auc = roc_auc_score(yva, p.predict_proba(Xva)[:, 1])
            self.search_.append({"C": c, "val_auc": auc})
            if auc > best[0]:
                best = (auc, p, c)
        self.val_auc_, self.pipe, self.C_ = best
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)[:, 1]

    def coefficients(self):
        lr = self.pipe.named_steps["lr"]
        return dict(zip(self.features, lr.coef_[0].tolist())), float(lr.intercept_[0])

    def explain(self, x_row) -> list[tuple[str, float]]:
        """Contribution de chaque feature au logit (coef × valeur standardisée), triée."""
        sc, lr = self.pipe.named_steps["sc"], self.pipe.named_steps["lr"]
        z = (np.asarray(x_row, dtype=float) - sc.mean_) / sc.scale_
        contrib = lr.coef_[0] * z
        order = np.argsort(-np.abs(contrib))
        return [(self.features[i], float(contrib[i])) for i in order]

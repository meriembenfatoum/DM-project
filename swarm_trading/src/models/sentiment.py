"""
sentiment.py — Modèles d'analyse de sentiment des titres financiers.

Deux approches, comparées sur le même découpage :
  1. NaiveBayesSentiment  : TF-IDF (uni+bigrammes) + Naive Bayes multinomial.
  2. TransformerSentiment : petit encodeur Transformer entraîné depuis zéro (PyTorch).

Les deux exposent la même interface :
    fit(texts, labels) ; predict_proba(texts) -> (n, 3) ; predict(texts)
Classes : 0 = negative, 1 = neutral, 2 = positive.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:[.,]\d+)?|[%€$£+\-]")


def tokenize(text: str) -> list[str]:
    """Tokenisation simple : minuscules, mots, nombres remplacés par <num>, symboles financiers gardés."""
    toks = _TOKEN.findall(text.lower())
    return ["<num>" if t[0].isdigit() else t for t in toks]


# ---------------------------------------------------------------------------
# 1) Naive Bayes
# ---------------------------------------------------------------------------
class NaiveBayesSentiment:
    """TF-IDF + MultinomialNB. Le lissage alpha est choisi par validation croisée
    stratifiée (5 plis) UNIQUEMENT sur le jeu d'entraînement."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.pipe = None
        self.best_params_ = None

    def fit(self, texts, y):
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                                      ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("nb", MultinomialNB()),
        ])
        grid = {"nb__alpha": [0.01, 0.03, 0.1, 0.3, 1.0], "tfidf__ngram_range": [(1, 1), (1, 2)]}
        cv = StratifiedKFold(5, shuffle=True, random_state=self.seed)
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=1)
        gs.fit(list(texts), np.asarray(y))
        self.pipe, self.best_params_, self.cv_score_ = gs.best_estimator_, gs.best_params_, gs.best_score_
        return self

    def predict_proba(self, texts):
        return self.pipe.predict_proba(list(texts))

    def predict(self, texts):
        return self.predict_proba(texts).argmax(1)

    def top_words(self, k=12):
        """Mots les plus discriminants par classe (log P(mot|classe) - moyenne) — utile pour l'interprétation."""
        vec, nb = self.pipe.named_steps["tfidf"], self.pipe.named_steps["nb"]
        vocab = np.array(vec.get_feature_names_out())
        lp = nb.feature_log_prob_
        out = {}
        for i, lab in enumerate(LABELS):
            score = lp[i] - lp.mean(0)
            out[lab] = vocab[np.argsort(score)[::-1][:k]].tolist()
        return out


# ---------------------------------------------------------------------------
# 2) Transformer léger
# ---------------------------------------------------------------------------
class Vocab:
    PAD, UNK, CLS = "<pad>", "<unk>", "<cls>"

    def __init__(self, min_freq=2):
        self.min_freq = min_freq

    def build(self, texts):
        cnt = Counter(t for s in texts for t in tokenize(s))
        self.itos = [self.PAD, self.UNK, self.CLS] + sorted(w for w, c in cnt.items() if c >= self.min_freq)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        return self

    def encode(self, text, max_len):
        ids = [self.stoi[self.CLS]] + [self.stoi.get(t, 1) for t in tokenize(text)]
        ids = ids[:max_len]
        return ids + [0] * (max_len - len(ids))

    def __len__(self):
        return len(self.itos)


class PositionalEncoding(nn.Module):
    """Encodage positionnel sinusoïdal (Vaswani et al., 2017)."""

    def __init__(self, d_model, max_len):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TinyTransformer(nn.Module):
    """Embedding -> encodage positionnel -> N couches d'encodeur (self-attention multi-têtes)
    -> représentation du jeton <cls> -> couche linéaire (3 classes)."""

    def __init__(self, vocab_size, d_model=64, n_heads=4, n_layers=2, ff=128, max_len=64, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = PositionalEncoding(d_model, max_len)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, 3)

    def forward(self, ids):
        mask = ids == 0                                  # positions de padding ignorées par l'attention
        h = self.enc(self.pos(self.emb(ids)), src_key_padding_mask=mask)
        return self.head(self.drop(h[:, 0]))             # jeton <cls>


class TransformerSentiment:
    def __init__(self, cfg: dict, seed: int = 42):
        self.cfg, self.seed = cfg, seed
        self.history = []

    def _tensor(self, texts):
        return torch.tensor([self.vocab.encode(t, self.cfg["max_len"]) for t in texts], dtype=torch.long)

    def fit(self, texts, y, val_texts, val_y):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        c = self.cfg
        self.vocab = Vocab(c["vocab_min_freq"]).build(texts)
        self.model = TinyTransformer(len(self.vocab), c["d_model"], c["n_heads"], c["n_layers"], c["ff"], c["max_len"], c["dropout"])
        X, Y = self._tensor(texts), torch.tensor(np.asarray(y), dtype=torch.long)
        Xv, Yv = self._tensor(val_texts), np.asarray(val_y)
        # pondération des classes (la classe « negative » est minoritaire)
        w = torch.tensor(len(Y) / (3 * np.bincount(Y.numpy(), minlength=3)), dtype=torch.float)
        loss_fn = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(self.model.parameters(), lr=c["lr"], weight_decay=1e-2)
        best, best_state, wait = -1, None, 0
        from sklearn.metrics import f1_score
        for ep in range(c["epochs"]):
            self.model.train()
            perm = torch.randperm(len(X))
            tot = 0.0
            for i in range(0, len(X), c["batch"]):
                idx = perm[i:i + c["batch"]]
                opt.zero_grad()
                loss = loss_fn(self.model(X[idx]), Y[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(idx)
            f1 = f1_score(Yv, self._proba(Xv).argmax(1), average="macro")
            self.history.append({"epoch": ep + 1, "train_loss": tot / len(X), "val_f1_macro": f1})
            if f1 > best:
                best, wait = f1, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                wait += 1
                if wait >= 8:
                    break
        self.model.load_state_dict(best_state)
        self.best_val_f1_ = best
        return self

    @torch.no_grad()
    def _proba(self, X):
        self.model.eval()
        out = [torch.softmax(self.model(X[i:i + 512]), -1) for i in range(0, len(X), 512)]
        return torch.cat(out).numpy()

    def predict_proba(self, texts):
        return self._proba(self._tensor(list(texts)))

    def predict(self, texts):
        return self.predict_proba(texts).argmax(1)

    # -- sauvegarde / chargement ------------------------------------------------
    def save(self, path):
        torch.save({"cfg": self.cfg, "itos": self.vocab.itos, "state": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=False)
        obj = cls(ck["cfg"])
        obj.vocab = Vocab(ck["cfg"]["vocab_min_freq"])
        obj.vocab.itos = ck["itos"]
        obj.vocab.stoi = {w: i for i, w in enumerate(ck["itos"])}
        c = ck["cfg"]
        obj.model = TinyTransformer(len(obj.vocab), c["d_model"], c["n_heads"], c["n_layers"], c["ff"], c["max_len"], c["dropout"])
        obj.model.load_state_dict(ck["state"])
        obj.model.eval()
        return obj

"""Этап 2. Candidate Classification: TF-IDF+LogReg + HistGradientBoosting.

OOF по chat_id (GroupKFold): и LR, и GBM без утечки на train — для честного подбора порога/ансамбля.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .features import dense_matrix


class CandidateModel:
    def __init__(
        self,
        n_folds: int = 5,
        seed: int = 0,
        *,
        soft_offer: bool = False,
        hard_neg: bool = False,
        lr_C: float = 2.0,
        gbm_max_iter: int = 300,
        gbm_min_samples_leaf: int = 20,
    ):
        self.n_folds = n_folds
        self.seed = seed
        self.soft_offer = soft_offer
        self.hard_neg = hard_neg
        self.lr_C = lr_C
        self.gbm_max_iter = gbm_max_iter
        self.gbm_min_samples_leaf = gbm_min_samples_leaf
        self.tfidf = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, min_df=3, sublinear_tf=True)
        self.lr = self._new_lr()
        self.gbm = self._new_gbm()

    def _new_lr(self) -> LogisticRegression:
        return LogisticRegression(C=self.lr_C, max_iter=2000)

    def _new_gbm(self) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_iter=self.gbm_max_iter,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=self.gbm_min_samples_leaf,
            l2_regularization=1.0,
            random_state=self.seed,
        )

    def _dm(self, frame: pd.DataFrame) -> pd.DataFrame:
        return dense_matrix(frame, soft_offer=self.soft_offer, hard_neg=self.hard_neg)

    def fit(self, frame: pd.DataFrame, sample_weight: np.ndarray | None = None) -> "CandidateModel":
        y = frame.label.values
        groups = frame.chat_id.values
        oof_lr = np.zeros(len(frame))
        oof_gbm = np.zeros(len(frame))
        gkf = GroupKFold(self.n_folds)
        for tr, va in gkf.split(frame, y, groups=groups):
            f_tr, f_va = frame.iloc[tr], frame.iloc[va]
            w_tr = None if sample_weight is None else sample_weight[tr]
            tfidf = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, min_df=3, sublinear_tf=True)
            Xt_tr = tfidf.fit_transform(f_tr.ctx)
            Xt_va = tfidf.transform(f_va.ctx)
            lr = self._new_lr()
            lr.fit(Xt_tr, f_tr.label.values, sample_weight=w_tr)
            oof_lr[va] = lr.predict_proba(Xt_va)[:, 1]
            gbm = self._new_gbm()
            X_tr = self._dm(f_tr)
            X_tr["text_lr"] = lr.predict_proba(Xt_tr)[:, 1]
            X_va = self._dm(f_va)
            X_va["text_lr"] = oof_lr[va]
            gbm.fit(X_tr, f_tr.label.values, sample_weight=w_tr)
            oof_gbm[va] = gbm.predict_proba(X_va)[:, 1]

        self.tfidf.fit(frame.ctx)
        self.lr.fit(self.tfidf.transform(frame.ctx), y, sample_weight=sample_weight)
        p_lr_full = self.lr.predict_proba(self.tfidf.transform(frame.ctx))[:, 1]
        self.gbm.fit(self._stack(frame, p_lr_full), y, sample_weight=sample_weight)
        self.oof_text_proba_ = oof_lr
        self.oof_proba_ = oof_gbm
        return self

    def text_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.lr.predict_proba(self.tfidf.transform(frame.ctx))[:, 1]

    def _stack(self, frame: pd.DataFrame, text_p: np.ndarray) -> pd.DataFrame:
        X = self._dm(frame)
        X["text_lr"] = text_p
        return X

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.gbm.predict_proba(self._stack(frame, self.text_proba(frame)))[:, 1]


def hard_neg_sample_weight(frame: pd.DataFrame, base: float = 1.0, boost: float = 3.0) -> np.ndarray:
    """Усилить вес отрицательных кандидатов с hard-neg паттернами (E6)."""
    from .features import HARD_NEG_DENSE

    w = np.full(len(frame), base, dtype=float)
    neg = frame.label.values == 0
    hard = np.zeros(len(frame), dtype=bool)
    for c in HARD_NEG_DENSE:
        if c in frame.columns:
            hard |= frame[c].astype(bool).to_numpy()
    w[neg & hard] = boost
    return w
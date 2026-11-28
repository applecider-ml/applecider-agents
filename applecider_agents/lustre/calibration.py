"""Standardized Max-Mondrian Conformal Calibration & Shrinkage Latent-Logit Disguise Detection."""
from __future__ import annotations

import math
from typing import Any
import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """Exact finite-sample split/Mondrian conformal quantile ceil((n+1)*(1-alpha))/n."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        return float("inf")
    k = int(math.ceil((n + 1) * (1.0 - alpha) - 1e-12))
    return float("inf") if k > n else float(s[max(k - 1, 0)])


class StandardizedMaxMondrianCalibrator:
    """Simultaneous covariate-stratum (h, m) and worst-class conformal calibrator without rare-cell shattering."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_y: np.ndarray,
        cal_strata: np.ndarray,
        oof_probs: np.ndarray | None = None,
        oof_y: np.ndarray | None = None,
        oof_strata: np.ndarray | None = None,
    ) -> "StandardizedMaxMondrianCalibrator":
        p = np.clip(np.asarray(cal_probs, dtype=np.float64), 1e-8, 1.0)
        p /= p.sum(axis=1, keepdims=True)
        y = np.asarray(cal_y, dtype=np.int64)
        st = np.asarray(cal_strata)
        self.n_classes_ = p.shape[1]

        self.shift_: dict[Any, float] = {}
        if oof_probs is not None and oof_y is not None and oof_strata is not None:
            tp = np.clip(np.asarray(oof_probs, dtype=np.float64), 1e-8, 1.0)
            tp /= tp.sum(axis=1, keepdims=True)
            ts = 1.0 - tp[np.arange(len(oof_y)), oof_y]
            g_med = float(np.median(ts))
            for sv in np.unique(oof_strata):
                m = oof_strata == sv
                if int(np.sum(m)) >= 20:
                    s_med = float(np.median(ts[m]))
                    self.shift_[sv] = float(np.clip(0.15 * (s_med - g_med), -0.08, 0.08))

        s_mat = self._scores(p, st)
        cal_s = s_mat[np.arange(len(y)), y]
        self.q_global_ = conformal_quantile(cal_s, self.alpha)
        min_n = int(math.ceil((1.0 - self.alpha) / self.alpha - 1e-12))

        self.q_cov_: dict[Any, float] = {}
        for sv in np.unique(st):
            m = st == sv
            self.q_cov_[sv] = conformal_quantile(cal_s[m], self.alpha) if int(np.sum(m)) >= min_n else self.q_global_

        self.q_cls_ = np.full(self.n_classes_, self.q_global_, dtype=np.float64)
        for c in range(self.n_classes_):
            mc = y == c
            if int(np.sum(mc)) >= min_n:
                self.q_cls_[c] = conformal_quantile(cal_s[mc], self.alpha)
            elif int(np.sum(mc)) >= 3:
                self.q_cls_[c] = max(float(np.max(cal_s[mc])), self.q_global_)
        return self

    def _scores(self, p: np.ndarray, strata: np.ndarray) -> np.ndarray:
        raw = 1.0 - p
        if not self.shift_:
            return raw
        sh = np.array([self.shift_.get(s, 0.0) for s in strata], dtype=np.float64)[:, None]
        return raw - sh

    def predict_sets(self, probs: np.ndarray, strata: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-8, 1.0)
        p /= p.sum(axis=1, keepdims=True)
        st = np.asarray(strata)
        s_mat = self._scores(p, st)
        q_cov = np.array([self.q_cov_.get(s, self.q_global_) for s in st], dtype=np.float64)[:, None]
        sets = s_mat <= np.maximum(q_cov, self.q_cls_[None, :])
        empty = ~np.any(sets, axis=1)
        if np.any(empty):
            sets[empty, np.argmax(p[empty], axis=1)] = True
        return sets


class ShrinkageDisguiseDetector:
    """Pure-NumPy shrinkage tied-covariance Mahalanobis + progenitor conflict free energy OOD scorer."""

    def __init__(self, shrinkage: float = 0.10, lambda_conflict: float = 0.65) -> None:
        self.shrinkage = shrinkage
        self.lambda_conflict = lambda_conflict

    def fit(self, h_train: np.ndarray, y_train: np.ndarray, coarse_logits_train: np.ndarray, n_classes: int) -> "ShrinkageDisguiseDetector":
        h = np.asarray(h_train, dtype=np.float64)
        h /= np.clip(np.linalg.norm(h, axis=1, keepdims=True), 1e-8, None)
        y = np.asarray(y_train, dtype=np.int64)
        d = h.shape[1]
        self.means_ = np.zeros((n_classes, d), dtype=np.float64)
        centered = np.zeros_like(h)
        for c in range(n_classes):
            m = y == c
            if np.any(m):
                self.means_[c] = np.mean(h[m], axis=0)
                centered[m] = h[m] - self.means_[c]
        emp_cov = (centered.T @ centered) / max(len(h) - 1, 1)
        trace_mean = float(np.trace(emp_cov)) / max(d, 1)
        reg_cov = (1.0 - self.shrinkage) * emp_cov + self.shrinkage * trace_mean * np.eye(d)
        self.precision_ = np.linalg.pinv(reg_cov)

        m_tr = self._maha(h)
        c_tr = self._conflict(coarse_logits_train)
        self.m_med_ = float(np.median(m_tr))
        self.m_iqr_ = max(float(np.percentile(m_tr, 75) - np.percentile(m_tr, 25)), 1e-4)
        self.c_med_ = float(np.median(c_tr))
        self.c_iqr_ = max(float(np.percentile(c_tr, 75) - np.percentile(c_tr, 25)), 1e-4)
        return self

    def _maha(self, h_norm: np.ndarray) -> np.ndarray:
        diff = h_norm[:, None, :] - self.means_[None, :, :]
        d2 = np.einsum("ncd,de,nce->nc", diff, self.precision_, diff)
        return np.sqrt(np.maximum(np.min(d2, axis=1), 0.0))

    def _conflict(self, ell_g: np.ndarray) -> np.ndarray:
        eg = np.asarray(ell_g, dtype=np.float64)
        mx = np.max(eg, axis=1, keepdims=True)
        lse = mx[:, 0] + np.log(np.sum(np.exp(eg - mx), axis=1))
        pg = np.exp(eg - lse[:, None])
        ent = -np.sum(pg * np.log(np.clip(pg, 1e-8, 1.0)), axis=1)
        return -lse + 0.35 * ent

    def score(self, h_eval: np.ndarray, coarse_logits_eval: np.ndarray) -> np.ndarray:
        h = np.asarray(h_eval, dtype=np.float64)
        h /= np.clip(np.linalg.norm(h, axis=1, keepdims=True), 1e-8, None)
        zm = (self._maha(h) - self.m_med_) / self.m_iqr_
        zc = (self._conflict(coarse_logits_eval) - self.c_med_) / self.c_iqr_
        return zm + self.lambda_conflict * zc

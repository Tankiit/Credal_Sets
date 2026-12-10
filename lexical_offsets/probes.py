"""Linear concept and task probes, and the visible/kernel decomposition.

For a probe ``C(h) = W h + b`` the *visible* subspace is the row space of
``W`` and the *kernel* is its orthogonal complement.  For an offset
``d = h' - h``::

    d_vis = P d,      d_ker = (I - P) d,      P = W^T (W W^T)^+ W

The probe change is exactly ``W d = W d_vis``; the bias cancels because it is
the same at ``h`` and ``h'``.  The task effect of the offset is decomposed with
the gradient ``u`` of the task probe at ``h``::

    u . d = u . d_vis + u . d_ker
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, roc_auc_score



def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


@dataclass
class ConceptProbe:
    coef: np.ndarray          # (k, d), in the original h space
    intercept: np.ndarray     # (k,)
    names: list[str]

    @property
    def k(self) -> int:
        return self.coef.shape[0]

    @property
    def dim(self) -> int:
        return self.coef.shape[1]

    def logits(self, h: np.ndarray) -> np.ndarray:
        return h @ self.coef.T + self.intercept

    def probs(self, h: np.ndarray) -> np.ndarray:
        return _sigmoid(self.logits(h))

    def delta(self, h0: np.ndarray, h1: np.ndarray) -> np.ndarray:
        return (h1 - h0) @ self.coef.T

    def projection_matrix(self, ridge: float = 1e-6) -> np.ndarray:
        W = self.coef.astype(np.float64)
        gram = W @ W.T
        # Some concept probes can be constant (zero row) or nearly collinear, so
        # use a pseudo-inverse rather than a plain solve.
        gram = gram + ridge * max(1.0, float(np.trace(gram))) * np.eye(gram.shape[0])
        return W.T @ np.linalg.pinv(gram, rcond=1e-10) @ W

    def project(self, d: np.ndarray, P: np.ndarray | None = None) -> np.ndarray:
        P = self.projection_matrix() if P is None else P
        return d @ P.T

    def kernel(self, d: np.ndarray, P: np.ndarray | None = None) -> np.ndarray:
        return d - self.project(d, P)

    def auc(self, h: np.ndarray, C: np.ndarray) -> dict:
        p = self.probs(h)
        per = {}
        for j, name in enumerate(self.names):
            y = C[:, j]
            if len(np.unique(y)) < 2:
                per[name] = float("nan")
            else:
                per[name] = float(roc_auc_score(y, p[:, j]))
        vals = [v for v in per.values() if np.isfinite(v)]
        return {"mean_auc": float(np.mean(vals)) if vals else float("nan"), "per_concept": per}

    def accuracy(self, h: np.ndarray, C: np.ndarray, threshold: float = 0.5) -> float:
        p = (self.probs(h) >= threshold).astype(int)
        return float((p == C.astype(int)).mean())


def fit_concept_probe(h: np.ndarray, C: np.ndarray, names: list[str],
                      C_reg: float = 1.0, class_weight: str | None = "balanced") -> ConceptProbe:
    """One-vs-rest L2 logistic regression per concept, folded back to raw h."""
    k = C.shape[1]
    coef = np.zeros((k, h.shape[1]), dtype=np.float64)
    intercept = np.zeros(k, dtype=np.float64)
    for j in range(k):
        y = C[:, j].astype(int)
        if len(np.unique(y)) < 2:
            continue
        clf = LogisticRegression(C=C_reg, max_iter=5000, class_weight=class_weight,
                                 solver="lbfgs")
        clf.fit(h, y)
        coef[j] = clf.coef_[0]
        intercept[j] = clf.intercept_[0]
    return ConceptProbe(coef=coef, intercept=intercept, names=list(names))


@dataclass
class TaskProbe:
    coef: np.ndarray          # (n_classes, d)
    intercept: np.ndarray     # (n_classes,)
    n_classes: int

    def logits(self, h: np.ndarray) -> np.ndarray:
        return h @ self.coef.T + self.intercept

    def proba(self, h: np.ndarray) -> np.ndarray:
        z = self.logits(h)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, h: np.ndarray) -> np.ndarray:
        return self.proba(h).argmax(1)

    def expected_rating(self, h: np.ndarray) -> np.ndarray:
        p = self.proba(h)
        return p @ np.arange(1, self.n_classes + 1, dtype=p.dtype)

    def score(self, h: np.ndarray) -> np.ndarray:
        """A scalar task score: expected rating for >2 classes, P(class 1) for binary."""
        if self.n_classes == 2:
            return self.proba(h)[:, 1]
        return self.expected_rating(h)

    def gradient(self, h: np.ndarray) -> np.ndarray:
        """Gradient of the scalar task score wrt h, shape (n, d)."""
        p = self.proba(h)
        if self.n_classes == 2:
            # d p1 / dh = p1 (w1 - E[w]); p1 = p[:,1]
            w = self.coef
            mean_w = p @ w
            return p[:, 1:2] * (w[1][None, :] - mean_w)
        w = self.coef
        mean_w = p @ w
        # sum_k p_k (w_k - mean_w)
        return np.einsum("nk,kd->nd", p, w) - mean_w

    def delta_score(self, h0: np.ndarray, h1: np.ndarray) -> np.ndarray:
        return self.score(h1) - self.score(h0)

    def evaluate(self, h: np.ndarray, y: np.ndarray) -> dict:
        pred = self.predict(h)
        out = {
            "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
        }
        if self.n_classes > 2:
            out["mae_expected_rating"] = float(mean_absolute_error(y + 1, self.expected_rating(h)))
        else:
            out["auc"] = float(roc_auc_score(y, self.proba(h)[:, 1]))
        return out


def fit_task_probe(h: np.ndarray, y: np.ndarray, n_classes: int | None = None,
                   C_reg: float = 1.0, class_weight: str | None = None) -> TaskProbe:
    n_classes = int(n_classes or (y.max() + 1))
    clf = LogisticRegression(C=C_reg, max_iter=5000, class_weight=class_weight, solver="lbfgs")
    clf.fit(h, y)
    coef = clf.coef_.astype(np.float64)
    intercept = clf.intercept_.astype(np.float64)
    if n_classes == 2 and coef.shape[0] == 1:
        # sklearn stores a binary logistic model as one row (log-odds of class 1).
        coef = np.vstack([np.zeros_like(coef), coef])
        intercept = np.asarray([0.0, intercept[0]], dtype=np.float64)
    return TaskProbe(coef=coef, intercept=intercept, n_classes=n_classes)


@dataclass
class RatingProbe:
    coef: np.ndarray
    intercept: float

    def predict(self, h: np.ndarray) -> np.ndarray:
        return h @ self.coef + self.intercept

    def evaluate(self, h: np.ndarray, y: np.ndarray) -> dict:
        pred = self.predict(h)
        from scipy.stats import spearmanr
        rho = spearmanr(pred, y).statistic
        return {
            "mae": float(mean_absolute_error(y + 1, pred)),
            "spearman": float(rho) if np.isfinite(rho) else float("nan"),
        }


def fit_rating_probe(h: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> RatingProbe:
    reg = Ridge(alpha=alpha).fit(h, y + 1.0)
    return RatingProbe(coef=reg.coef_.astype(np.float64), intercept=float(reg.intercept_))


def offset_decomposition(d: np.ndarray, concept: ConceptProbe, task: TaskProbe | RatingProbe,
                         h0: np.ndarray, P: np.ndarray | None = None) -> dict:
    """Decompose one offset into probe-visible / kernel parts and task effects."""
    d = np.asarray(d, dtype=np.float64)
    P = concept.projection_matrix() if P is None else P
    d_vis = d @ P.T
    d_ker = d - d_vis

    # Probe change (logits); the intercept cancels.
    dprobe = concept.coef.astype(np.float64) @ d

    if isinstance(task, TaskProbe):
        u = task.gradient(np.asarray(h0, dtype=np.float64)[None, :])[0]
    else:
        u = task.coef.astype(np.float64)

    t_total = float(np.dot(u, d))
    t_vis = float(np.dot(u, d_vis))
    t_ker = float(np.dot(u, d_ker))
    abs_total = abs(t_vis) + abs(t_ker)
    return {
        "d": d,
        "d_vis": d_vis,
        "d_ker": d_ker,
        "dprobe": dprobe,
        "task_grad": u,
        "task_total_lin": t_total,
        "task_vis": t_vis,
        "task_ker": t_ker,
        "task_kernel_frac": float(abs(t_ker) / abs_total) if abs_total > 1e-12 else float("nan"),
        "task_visible_frac": float(abs(t_vis) / abs_total) if abs_total > 1e-12 else float("nan"),
        "task_kernel_share_signed": float(t_ker / t_total) if abs(t_total) > 1e-12 else float("nan"),
        "norm": float(np.linalg.norm(d)),
        "norm_vis": float(np.linalg.norm(d_vis)),
        "norm_ker": float(np.linalg.norm(d_ker)),
        "norm_vis_frac": float(np.linalg.norm(d_vis) / max(np.linalg.norm(d), 1e-12)),
    }

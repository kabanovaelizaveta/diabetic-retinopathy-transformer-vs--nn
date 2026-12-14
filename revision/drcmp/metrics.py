"""All metrics requested by the editor and reviewers.  numpy / scipy / sklearn only.

Conventions (to be stated in the paper):
  * natural logarithm everywhere (entropy in nats, max = ln 5 = 1.609);
  * macro averaging for precision / recall / F1; accuracy = overall accuracy;
  * ECE with 15 equal-width confidence bins;
  * MC quantities use the T stochastic passes p_t (T = 25):
      p_bar            = mean_t p_t                          (predictive distribution)
      predictive H     = H(p_bar)                            (total uncertainty)
      expected H       = mean_t H(p_t)                       (aleatoric part)
      mutual info      = predictive H - expected H           (epistemic part)
      variance         = mean_k Var_t p_t[k]                  (across passes, NOT classes)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

K = 5
EPS = 1e-12


# ----------------------------------------------------------------- basics
def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    return -np.sum(p * np.log(p + EPS), axis=axis)


def classification(y: np.ndarray, p: np.ndarray) -> dict:
    yhat = p.argmax(1)
    return {
        "acc": accuracy_score(y, yhat),
        "qwk": cohen_kappa_score(y, yhat, weights="quadratic"),
        "f1_macro": f1_score(y, yhat, average="macro", zero_division=0),
        "precision_macro": precision_score(y, yhat, average="macro", zero_division=0),
        "recall_macro": recall_score(y, yhat, average="macro", zero_division=0),
        "auc_macro_ovr": roc_auc_score(y, p, multi_class="ovr", average="macro",
                                       labels=list(range(K))),
    }


def confusion_counts(y, p) -> np.ndarray:
    return confusion_matrix(y, p.argmax(1), labels=list(range(K)))


# ----------------------------------------------------------------- calibration
def ece(y, p, n_bins: int = 15) -> float:
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, n_bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(out)


def reliability_bins(y, p, n_bins: int = 15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        rows.append((lo, hi, int(m.sum()),
                     float(conf[m].mean()) if m.any() else np.nan,
                     float((pred[m] == y[m]).mean()) if m.any() else np.nan))
    return rows


def brier(y, p) -> float:
    onehot = np.eye(K)[y]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def nll(y, p) -> float:
    return float(-np.mean(np.log(p[np.arange(len(y)), y] + EPS)))


def calibration(y, p) -> dict:
    return {"ece": ece(y, p), "brier": brier(y, p), "nll": nll(y, p)}


def fit_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Temperature scaling (Guo et al., 2017), fitted on the VALIDATION set."""
    def loss(log_t):
        lp = log_softmax(logits_val / np.exp(log_t), axis=1)
        return -lp[np.arange(len(y_val)), y_val].mean()
    r = minimize_scalar(loss, bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))


def fit_temperature_mc(mc_logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """Temperature fitted on the SAME quantity that is evaluated: the MC-averaged
    predictive distribution  p_bar(T) = mean_t softmax(z_t / T)  (validation NLL)."""
    idx = np.arange(len(y_val))

    def loss(log_t):
        p = softmax(mc_logits_val / np.exp(log_t), axis=2).mean(0)
        return -np.log(p[idx, y_val] + EPS).mean()
    r = minimize_scalar(loss, bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))


# ----------------------------------------------------------------- MC uncertainty
def mc_summary(mc_logits: np.ndarray, temperature: float = 1.0) -> dict:
    """mc_logits: (T, N, K).  Returns per-sample arrays."""
    pt = softmax(mc_logits / temperature, axis=2)
    pbar = pt.mean(0)
    pred_h = entropy(pbar)
    exp_h = entropy(pt).mean(0)
    return {"p": pbar, "confidence": pbar.max(1), "pred_entropy": pred_h,
            "expected_entropy": exp_h, "mutual_info": pred_h - exp_h,
            "variance": pt.var(0).mean(1)}


# ----------------------------------------------------------------- error detection
def error_detection(y, p, score: np.ndarray) -> float:
    """AUROC of an uncertainty score (higher = more uncertain) for detecting errors."""
    err = (p.argmax(1) != y).astype(int)
    if err.min() == err.max():
        return float("nan")
    return float(roc_auc_score(err, score))


def risk_coverage(y, p, score: np.ndarray):
    """Selective prediction: keep the most certain samples first.
    Returns coverage, risk (error rate on kept samples) and AURC."""
    order = np.argsort(score, kind="stable")          # low uncertainty first
    err = (p.argmax(1) != y)[order].astype(float)
    n = len(err)
    coverage = np.arange(1, n + 1) / n
    risk = np.cumsum(err) / np.arange(1, n + 1)
    return coverage, risk, float(risk.mean())


# ----------------------------------------------------------------- Reliability Score
def reliability_score(qwk: float, mean_entropy: float, mean_confidence: float,
                      alpha: float = 1.0, beta: float = 0.5, gamma: float = 0.5,
                      eps: float = 1e-8) -> float:
    """RS exactly as implemented (and as it must be written in the paper):
        RS = exp( a*ln(QWK) + b*ln(1 - H_norm) + g*ln(C) )
           = QWK^a * (1 - H_norm)^b * C^g,       H_norm = H_mean / ln K,  RS in [0, 1].
    """
    h = float(np.clip(mean_entropy / np.log(K), 0, 1))
    return float(np.exp(alpha * np.log(qwk + eps) + beta * np.log(1 - h + eps)
                        + gamma * np.log(mean_confidence + eps)))


# ----------------------------------------------------------------- statistics
# metric functions with the (y, p) signature used by the bootstrap helpers
def _cm(y, yhat):
    return np.bincount(y * K + yhat, minlength=K * K).reshape(K, K).astype(float)


def qwk_fn(y, p):
    """Quadratic weighted kappa (fast numpy version, identical to sklearn)."""
    cm = _cm(np.asarray(y), p.argmax(1))
    n = cm.sum()
    w = (np.subtract.outer(np.arange(K), np.arange(K)) ** 2) / (K - 1) ** 2
    expected = np.outer(cm.sum(1), cm.sum(0)) / n
    den = (w * expected).sum()
    return 1.0 - (w * cm).sum() / den if den > 0 else 0.0


def acc_fn(y, p):
    return float((p.argmax(1) == y).mean())


def f1_fn(y, p):
    """Macro F1 over the 5 classes, zero_division = 0 (fast numpy version)."""
    cm = _cm(np.asarray(y), p.argmax(1))
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(K), where=denom > 0)
    return float(f1.mean())


def auc_fn(y, p):
    return roc_auc_score(y, p, multi_class="ovr", average="macro", labels=list(range(K)))


def bootstrap_ci(y, p, fn, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        try:
            vals.append(fn(y[i], p[i]))
        except ValueError:
            continue
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(fn(y, p)), float(lo), float(hi)


def paired_bootstrap(y, p_a, p_b, fn, n_boot: int = 2000, seed: int = 0):
    """Difference fn(A) - fn(B) on the same test images, CI and two-sided p-value."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        try:
            d.append(fn(y[i], p_a[i]) - fn(y[i], p_b[i]))
        except ValueError:
            continue
    d = np.asarray(d)
    obs = fn(y, p_a) - fn(y, p_b)
    p_val = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"diff": float(obs), "ci_low": float(np.percentile(d, 2.5)),
            "ci_high": float(np.percentile(d, 97.5)), "p": float(min(1.0, p_val))}


def mcnemar(y, p_a, p_b) -> dict:
    """Exact McNemar test on per-image correctness."""
    from scipy.stats import binomtest
    a, b = p_a.argmax(1) == y, p_b.argmax(1) == y
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_only_correct": n01, "b_only_correct": n10, "p": float(p)}


# ----------------------------------------------------------------- one-shot report
def full_report(y, logits, mc_logits, temperature: float = 1.0) -> dict:
    """Everything for one model / seed / partition."""
    p_det = softmax(logits / temperature, axis=1)
    mc = mc_summary(mc_logits, temperature)
    p = mc["p"]
    out = {f"{k}": v for k, v in classification(y, p).items()}
    out.update({f"det_{k}": v for k, v in classification(y, p_det).items()})
    out.update(calibration(y, p))
    out.update({
        "mean_confidence": float(mc["confidence"].mean()),
        "mean_pred_entropy": float(mc["pred_entropy"].mean()),
        "mean_expected_entropy": float(mc["expected_entropy"].mean()),
        "mean_mutual_info": float(mc["mutual_info"].mean()),
        "mean_variance": float(mc["variance"].mean()),
        "auroc_err_entropy": error_detection(y, p, mc["pred_entropy"]),
        "auroc_err_mi": error_detection(y, p, mc["mutual_info"]),
        "auroc_err_1mconf": error_detection(y, p, 1 - mc["confidence"]),
        "aurc_entropy": risk_coverage(y, p, mc["pred_entropy"])[2],
        "temperature": temperature,
    })
    out["rs"] = reliability_score(out["qwk"], out["mean_pred_entropy"], out["mean_confidence"])
    return out

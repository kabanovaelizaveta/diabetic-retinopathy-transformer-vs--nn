"""Test-set analysis for the revision (no GPU needed).

For every run (model, seed):
  * temperature fitted on that run's VALIDATION logits, applied to its test logits;
  * all metrics on the untouched TEST set, raw and temperature-scaled;
  * per-class recall / F1, confusion matrix in counts, bootstrap 95 % CIs.
Across seeds: mean +/- SD.
Model comparisons (same test images within a seed): McNemar, paired bootstrap
(QWK, accuracy, macro-F1, macro-AUC), DeLong for referable DR (grade >= 2),
plus a paired t-test over the 5 seed-level differences.
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import softmax
from sklearn.metrics import f1_score, recall_score, roc_auc_score

from . import metrics as M

MODEL_LABELS = {"densenet121_acbam": "DenseNet121 + Adaptive CBAM",
                "densenet121": "DenseNet121",
                "swin_tiny": "Swin-Tiny"}
MODEL_SHORT = {"densenet121_acbam": "DenseNet121+ACBAM", "densenet121": "DenseNet121",
               "swin_tiny": "Swin-Tiny"}
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


# ----------------------------------------------------------------- loading
def find_runs(runs_dir: str) -> pd.DataFrame:
    rows = []
    for d in sorted(os.listdir(runs_dir)):
        p = os.path.join(runs_dir, d)
        if not (os.path.exists(os.path.join(p, "preds_test.npz"))
                and os.path.exists(os.path.join(p, "preds_val.npz"))):
            continue
        model, seed = d.rsplit("_seed", 1)
        rows.append({"model": model, "seed": int(seed), "dir": p})
    return pd.DataFrame(rows).sort_values(["model", "seed"]).reset_index(drop=True)


def load_run(run_dir: str) -> dict:
    v = np.load(os.path.join(run_dir, "preds_val.npz"), allow_pickle=True)
    t = np.load(os.path.join(run_dir, "preds_test.npz"), allow_pickle=True)
    T = M.fit_temperature_mc(v["mc_logits"], v["y"])
    return {"T": T, "y": t["y"].astype(int), "idx": t["idx"], "logits": t["logits"],
            "mc_logits": t["mc_logits"], "best_stage": str(v["best_stage"]),
            "best_epoch": int(v["best_epoch"])}


def probs(run: dict, scaled: bool) -> np.ndarray:
    """MC-averaged predictive probabilities on test."""
    return M.mc_summary(run["mc_logits"], run["T"] if scaled else 1.0)["p"]


# ----------------------------------------------------------------- DeLong
def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong_test(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> dict:
    """Two correlated ROC AUCs on the same samples (DeLong et al., 1988;
    fast algorithm of Sun & Xu, 2014).  y binary."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v01, v10 = [], [], []
    for s in (s1, s2):
        tx, ty = _midrank(s[pos]), _midrank(s[neg])
        tz = _midrank(np.concatenate([s[pos], s[neg]]))
        auc = tz[:m].sum() / (m * n) - (m + 1) / (2 * n)
        aucs.append(auc)
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    sx, sy = np.cov(np.vstack(v01)), np.cov(np.vstack(v10))
    cov = sx / m + sy / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
            "diff": float(aucs[0] - aucs[1]), "p": float(2 * stats.norm.sf(abs(z)))}


def referable_score(p: np.ndarray) -> np.ndarray:
    """P(grade >= 2) - referable diabetic retinopathy."""
    return p[:, 2:].sum(1)


# ----------------------------------------------------------------- per run
def run_table(runs: pd.DataFrame, n_boot: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (per-run metrics, per-run per-class metrics, cache of loaded runs)."""
    rows, cls_rows, cache = [], [], {}
    for r in runs.itertuples():
        run = load_run(r.dir)
        cache[(r.model, r.seed)] = run
        y = run["y"]
        for scaled in (False, True):
            rep = M.full_report(y, run["logits"], run["mc_logits"], run["T"] if scaled else 1.0)
            rep.update({"model": r.model, "seed": r.seed, "calibration": "temp" if scaled else "raw",
                        "best_stage": run["best_stage"], "best_epoch": run["best_epoch"],
                        "n_test": len(y)})
            p = probs(run, scaled)
            rep["auc_referable"] = roc_auc_score((y >= 2).astype(int), referable_score(p))
            if not scaled:
                for name, fn in [("qwk", M.qwk_fn), ("acc", M.acc_fn), ("f1_macro", M.f1_fn),
                                 ("auc_macro_ovr", M.auc_fn)]:
                    _, lo, hi = M.bootstrap_ci(y, p, fn, n_boot=n_boot, seed=r.seed)
                    rep[f"{name}_ci_low"], rep[f"{name}_ci_high"] = lo, hi
            rows.append(rep)
        p = probs(run, False)
        rec = recall_score(y, p.argmax(1), labels=range(5), average=None, zero_division=0)
        f1 = f1_score(y, p.argmax(1), labels=range(5), average=None, zero_division=0)
        for c in range(5):
            cls_rows.append({"model": r.model, "seed": r.seed, "class": CLASS_NAMES[c],
                             "support": int((y == c).sum()), "recall": rec[c], "f1": f1[c]})
    return pd.DataFrame(rows), pd.DataFrame(cls_rows), cache


def summarise(per_run: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    g = per_run.groupby(["calibration", "model"])[cols]
    mean, sd = g.mean(), g.std(ddof=1)
    out = mean.copy().astype(object)
    for c in cols:
        out[c] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(mean[c], sd[c])]
    return out.reset_index()


def per_class_summary(cls: pd.DataFrame) -> pd.DataFrame:
    g = cls.groupby(["model", "class"])[["recall", "f1"]].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.reset_index()
    g["class"] = pd.Categorical(g["class"], CLASS_NAMES, ordered=True)
    return g.sort_values(["model", "class"])


# ----------------------------------------------------------------- comparisons
def compare(cache: dict, models: list[str], seeds: list[int], n_boot: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for a, b in itertools.combinations(models, 2):
        for s in seeds:
            ra, rb = cache.get((a, s)), cache.get((b, s))
            if ra is None or rb is None:
                continue
            assert np.array_equal(ra["idx"], rb["idx"]), "models must share the test split of a seed"
            y = ra["y"]
            pa, pb = probs(ra, False), probs(rb, False)
            row = {"model_a": a, "model_b": b, "seed": s}
            mc = M.mcnemar(y, pa, pb)
            row.update({"acc_a": M.acc_fn(y, pa), "acc_b": M.acc_fn(y, pb), "mcnemar_p": mc["p"]})
            for name, fn in [("qwk", M.qwk_fn), ("f1_macro", M.f1_fn), ("auc_macro_ovr", M.auc_fn)]:
                pb_ = M.paired_bootstrap(y, pa, pb, fn, n_boot=n_boot, seed=s)
                row.update({f"{name}_diff": pb_["diff"], f"{name}_ci_low": pb_["ci_low"],
                            f"{name}_ci_high": pb_["ci_high"], f"{name}_p": pb_["p"]})
            dl = delong_test((y >= 2).astype(int), referable_score(pa), referable_score(pb))
            row.update({"auc_referable_diff": dl["diff"], "delong_p": dl["p"]})
            rows.append(row)
    per_seed = pd.DataFrame(rows)

    # seed-level paired t-test of the differences (n = number of seeds)
    agg = []
    for (a, b), g in per_seed.groupby(["model_a", "model_b"]):
        rec = {"model_a": a, "model_b": b, "n_seeds": len(g)}
        for name, col in [("acc", None), ("qwk", "qwk_diff"), ("f1_macro", "f1_macro_diff"),
                          ("auc_macro_ovr", "auc_macro_ovr_diff"), ("auc_referable", "auc_referable_diff")]:
            d = (g["acc_a"] - g["acc_b"]).values if col is None else g[col].values
            rec[f"{name}_diff_mean"] = d.mean()
            rec[f"{name}_diff_sd"] = d.std(ddof=1) if len(d) > 1 else np.nan
            rec[f"{name}_ttest_p"] = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 else np.nan
        rec["mcnemar_sig_seeds"] = int((g["mcnemar_p"] < 0.05).sum())
        rec["delong_sig_seeds"] = int((g["delong_p"] < 0.05).sum())
        agg.append(rec)
    return per_seed, pd.DataFrame(agg)


# ----------------------------------------------------------------- figures
# Style of the original manuscript (Fig. 4-8): seaborn darkgrid, bold titles,
# green/red for correct/wrong, "Number of samples".  All figures use the TEST
# predictions of all seeds pooled (MC-averaged, raw probabilities).
def _models_in(cache):
    return [m for m in MODEL_LABELS if any(k[0] == m for k in cache)]


def _pooled(cache, m, scaled=False):
    runs = [r for (mm, _), r in sorted(cache.items()) if mm == m]
    y = np.concatenate([r["y"] for r in runs])
    mcs = [M.mc_summary(r["mc_logits"], r["T"] if scaled else 1.0) for r in runs]
    p = np.concatenate([s["p"] for s in mcs])
    h = np.concatenate([s["pred_entropy"] for s in mcs])
    return y, p, h, len(runs)


def fig_confusion(cache: dict, path: str) -> None:
    """Fig. 6 style, but in COUNTS (requested by the reviewers), summed over seeds."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from . import plotstyle
    plotstyle.apply()
    models = _models_in(cache)
    fig, axes = plt.subplots(1, len(models), figsize=(6.4 * len(models), 5.4))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        y, p, _, n_seeds = _pooled(cache, m)
        cm = M.confusion_counts(y, p)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=True, square=True,
                    annot_kws={"size": 11})
        ax.set_title(f"Confusion Matrix\n{MODEL_LABELS[m]}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plotstyle.panel_labels(fig, axes, y=-0.16)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_conf_entropy(cache: dict, m: str, path: str, scaled: bool = False) -> None:
    """Fig. 7 / Fig. 8 style: confidence and entropy, correct vs wrong."""
    import matplotlib.pyplot as plt
    from . import plotstyle
    plotstyle.apply()
    y, p, h, n_seeds = _pooled(cache, m, scaled)
    conf = p.max(1)
    ok = p.argmax(1) == y
    name = MODEL_SHORT[m]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, vals, bins, lab in [(axes[0], conf, np.linspace(0.2, 1.0, 33), "Confidence"),
                                (axes[1], h, np.linspace(0, np.log(5), 33), "Entropy (nats)")]:
        ax.hist(vals[ok], bins=bins, color=plotstyle.CORRECT, alpha=0.75, label="Correct")
        ax.hist(vals[~ok], bins=bins, color=plotstyle.WRONG, alpha=0.75, label="Wrong")
        ax.set_xlabel(lab)
        ax.set_ylabel("Number of samples")
        ax.legend()
    axes[0].set_title(f"{name} Confidence: Correct vs Wrong Predictions")
    axes[1].set_title(f"{name} Entropy: Correct vs Wrong Predictions")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_entropy_kde(cache: dict, path: str) -> None:
    """Fig. 4 / Fig. 5 style: predictive-entropy distribution with KDE, one panel per model."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from . import plotstyle
    plotstyle.apply()
    models = _models_in(cache)
    fig, axes = plt.subplots(1, len(models), figsize=(6.2 * len(models), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        _, _, h, _ = _pooled(cache, m)
        sns.histplot(h, bins=30, kde=True, ax=ax, color=plotstyle.MODEL_COLORS[m],
                     binrange=(0, np.log(5)))
        ax.set_title(f"Entropy Distribution (MC Dropout)\n{MODEL_LABELS[m]}")
        ax.set_xlabel("Entropy (nats)")
        ax.set_ylabel("Number of samples")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_reliability(cache: dict, path: str, n_bins: int = 15) -> None:
    import matplotlib.pyplot as plt
    from . import plotstyle
    plotstyle.apply()
    models = _models_in(cache)
    fig, axes = plt.subplots(1, len(models), figsize=(5.6 * len(models), 5.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        for scaled, style, lab in [(False, "o-", "Before temperature scaling"),
                                   (True, "s--", "After temperature scaling")]:
            y, p, _, _ = _pooled(cache, m, scaled)
            b = [x for x in M.reliability_bins(y, p, n_bins) if x[2] >= 10]
            ax.plot([x[3] for x in b], [x[4] for x in b], style, ms=5,
                    label=f"{lab} (ECE {M.ece(y, p):.3f})")
        ax.plot([0, 1], [0, 1], color="grey", lw=1, ls=":", label="Perfect calibration")
        ax.set_xlim(0.2, 1.0)
        ax.set_ylim(0.2, 1.02)
        ax.set_xlabel("Confidence")
        ax.set_title(f"Reliability Diagram\n{MODEL_LABELS[m]}")
        ax.legend(fontsize=9, loc="upper left")
    axes[0].set_ylabel("Accuracy")
    plotstyle.panel_labels(fig, axes, y=-0.17)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_risk_coverage(cache: dict, path: str) -> None:
    import matplotlib.pyplot as plt
    from . import plotstyle
    plotstyle.apply()
    fig, ax = plt.subplots(figsize=(7, 5))
    grid = np.linspace(0.05, 1, 96)
    for m in _models_in(cache):
        curves, aurcs = [], []
        for (mm, _), r in sorted(cache.items()):
            if mm != m:
                continue
            mc = M.mc_summary(r["mc_logits"], 1.0)
            cov, risk, aurc = M.risk_coverage(r["y"], mc["p"], mc["pred_entropy"])
            curves.append(np.interp(grid, cov, risk))
            aurcs.append(aurc)
        c = np.array(curves)
        col = plotstyle.MODEL_COLORS[m]
        ax.plot(grid, c.mean(0), color=col, lw=2,
                label=f"{MODEL_LABELS[m]} (AURC {np.mean(aurcs):.3f} ± {np.std(aurcs, ddof=1):.3f})")
        ax.fill_between(grid, c.mean(0) - c.std(0), c.mean(0) + c.std(0), color=col, alpha=0.15)
    ax.set_xlabel("Coverage (fraction of test images retained)")
    ax.set_ylabel("Risk (error rate)")
    ax.set_title("Risk–Coverage Curves (ranking by predictive entropy)")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------- driver
MAIN_CLS = ["acc", "qwk", "f1_macro", "precision_macro", "recall_macro", "auc_macro_ovr", "auc_referable"]
MAIN_REL = ["ece", "brier", "nll", "mean_confidence", "mean_pred_entropy", "mean_expected_entropy",
            "mean_mutual_info", "mean_variance", "auroc_err_entropy", "auroc_err_mi",
            "auroc_err_1mconf", "aurc_entropy", "rs", "temperature"]


def run_all(runs_dir: str, out_dir: str, n_boot: int = 1000) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    runs = find_runs(runs_dir)
    print(f"{len(runs)} runs found:", runs.groupby("model").seed.apply(list).to_dict())
    per_run, cls, cache = run_table(runs, n_boot=n_boot)
    per_run.to_csv(os.path.join(out_dir, "test_per_run.csv"), index=False)
    cls.to_csv(os.path.join(out_dir, "test_per_class_per_run.csv"), index=False)

    t_cls = summarise(per_run, MAIN_CLS)
    t_rel = summarise(per_run, MAIN_REL)
    t_pc = per_class_summary(cls)
    t_cls.to_csv(os.path.join(out_dir, "table_classification.csv"), index=False)
    t_rel.to_csv(os.path.join(out_dir, "table_reliability.csv"), index=False)
    t_pc.to_csv(os.path.join(out_dir, "table_per_class.csv"), index=False)

    models = [m for m in MODEL_LABELS if m in set(runs.model)]
    seeds = sorted(set(runs.seed))
    per_seed, agg = compare(cache, models, seeds)
    per_seed.to_csv(os.path.join(out_dir, "comparisons_per_seed.csv"), index=False)
    agg.to_csv(os.path.join(out_dir, "comparisons_summary.csv"), index=False)

    for name, fn in [("fig_confusion_counts.png", fig_confusion),
                     ("fig_entropy_distribution.png", fig_entropy_kde),
                     ("fig_reliability.png", fig_reliability),
                     ("fig_risk_coverage.png", fig_risk_coverage)]:
        fn(cache, os.path.join(out_dir, name))
    for m in models:
        fig_conf_entropy(cache, m, os.path.join(out_dir, f"fig_conf_entropy_{m}.png"))

    cm = {m: sum(M.confusion_counts(r["y"], probs(r, False)) for (mm, _), r in cache.items()
                 if mm == m).tolist() for m in models}
    json.dump({"confusion_counts_summed_over_seeds": cm,
               "runs": runs[["model", "seed"]].to_dict("records")},
              open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    return {"per_run": per_run, "classification": t_cls, "reliability": t_rel,
            "per_class": t_pc, "per_seed": per_seed, "comparisons": agg}

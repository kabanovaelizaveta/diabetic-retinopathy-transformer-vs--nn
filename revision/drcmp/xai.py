"""Explainability with the SAME methods for every model (answers Reviewer 2, point 5).

Methods
  gradcam   Grad-CAM on the last spatial feature map of each model
            (DenseNet121: after the final dense block; DenseNet121+ACBAM: AFTER the
            two attention blocks; Swin-Tiny: output of the last stage, 7x7 tokens).
  occlusion grey 32x32 patch (ImageNet mean colour), stride 32, drop in the
            probability of the predicted class.
  random    uniform random map - reference level for every metric.

Metrics (per image, target = class predicted on the full image, model.eval()):
  deletion AUC   most salient pixels replaced by the baseline in 20 steps of 5 %;
                 probability of the predicted class divided by its initial value,
                 area under the curve (lower = more faithful).
  insertion AUC  start from the baseline image and insert the most salient pixels;
                 same normalisation (higher = more faithful).
  energy         share of the total saliency mass in the top-10 % pixels
                 (compactness only; says nothing about correctness).
Baseline for deletion / insertion / occlusion: 0 in normalised space = ImageNet
mean colour, identical for all models because all use the same normalisation.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import data as D
from . import metrics as M

METHODS = ("gradcam", "occlusion", "random")
N_STEPS = 20
TOP_FRAC = 0.10
MODEL_LABELS = {"densenet121_acbam": "DenseNet121 + Adaptive CBAM",
                "densenet121": "DenseNet121", "swin_tiny": "Swin-Tiny"}


# ----------------------------------------------------------------- numpy helpers (tested on CPU)
def curve_auc(probs: np.ndarray, p0: float) -> float:
    """probs: probability of the target class at fractions 0, 1/N, ..., 1."""
    y = np.asarray(probs) / max(p0, 1e-8)
    x = np.linspace(0, 1, len(y))
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2)


def energy_concentration(sal: np.ndarray, top: float = TOP_FRAC) -> float:
    s = np.clip(sal.ravel(), 0, None)
    tot = s.sum()
    if tot <= 0:
        return float("nan")
    k = max(1, int(round(top * s.size)))
    return float(np.sort(s)[-k:].sum() / tot)


def sample_images(test_idx: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Same images for every model of a given seed."""
    rng = np.random.default_rng(10_000 + seed)
    return np.sort(rng.choice(test_idx, size=min(n, len(test_idx)), replace=False))


def normalise_map(m: np.ndarray) -> np.ndarray:
    m = m - m.min()
    return m / m.max() if m.max() > 0 else m


# ----------------------------------------------------------------- torch parts
def _torch():
    import torch
    import torch.nn.functional as F
    return torch, F


def load_model(run_dir: str, name: str, device):
    torch, _ = _torch()
    from .models import DRModel
    model = DRModel(name, pretrained=False).to(device)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def _forward_fmap(model, x):
    """Returns (logits, feature map tensor in the graph, function giving NCHW view)."""
    torch, F = _torch()
    if model.name.startswith("densenet121"):
        f = model.neck(model.backbone.forward_features(x))          # (B, C, 7, 7)
        logits = model.head(F.adaptive_avg_pool2d(f, 1).flatten(1))
        return logits, f, (lambda t: t)
    f = model.backbone.forward_features(x)                           # Swin: (B, 7, 7, C) NHWC
    pooled = model.backbone.forward_head(f, pre_logits=True)
    logits = model.head(pooled)
    if f.ndim == 3:                                                  # (B, L, C) in old timm
        side = int(round(f.shape[1] ** 0.5))
        return logits, f, (lambda t: t.reshape(t.shape[0], side, side, -1).permute(0, 3, 1, 2))
    return logits, f, (lambda t: t.permute(0, 3, 1, 2))


def gradcam(model, x, target):
    """x: (B,3,H,W) normalised, target: (B,) long.  Returns (B,H,W) numpy in [0,1]."""
    torch, F = _torch()
    with torch.enable_grad():
        x = x.clone().requires_grad_(False)
        logits, f, to_nchw = _forward_fmap(model, x)
        score = logits.gather(1, target[:, None]).sum()
        g = torch.autograd.grad(score, f)[0]
    a, g = to_nchw(f.detach()).float(), to_nchw(g).float()
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    return np.stack([normalise_map(c) for c in cam.cpu().numpy()])


def _probs(model, x, target, bs=64):
    torch, _ = _torch()
    out = []
    with torch.no_grad(), torch.autocast(x.device.type, enabled=x.device.type == "cuda"):
        for i in range(0, len(x), bs):
            out.append(torch.softmax(model(x[i:i + bs]).float(), 1)[:, target])
    return torch.cat(out).cpu().numpy()


def occlusion(model, x1, target: int, patch: int = 32, stride: int = 32):
    """x1: (3,H,W) single image.  Returns (H,W) map in [0,1]."""
    torch, F = _torch()
    H, W = x1.shape[-2:]
    pos = [(i, j) for i in range(0, H - patch + 1, stride) for j in range(0, W - patch + 1, stride)]
    batch = x1[None].repeat(len(pos), 1, 1, 1)
    for k, (i, j) in enumerate(pos):
        batch[k, :, i:i + patch, j:j + patch] = 0.0
    p0 = _probs(model, x1[None], target)[0]
    drop = p0 - _probs(model, batch, target)
    n = int(np.sqrt(len(pos)))
    m = torch.tensor(drop.reshape(n, n), dtype=torch.float32)[None, None]
    m = F.interpolate(m, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
    return normalise_map(np.clip(m, 0, None))


def deletion_insertion(model, x1, sal: np.ndarray, target: int, steps: int = N_STEPS):
    """Returns (deletion_auc, insertion_auc, p0)."""
    torch, _ = _torch()
    H, W = sal.shape
    rank = np.empty(H * W, dtype=np.int64)
    rank[np.argsort(-sal.ravel(), kind="stable")] = np.arange(H * W)
    rank = torch.tensor(rank.reshape(H, W), device=x1.device)
    n_k = torch.tensor([round(k / steps * H * W) for k in range(steps + 1)], device=x1.device)
    masks = (rank[None] < n_k[:, None, None]).float()[:, None]     # (steps+1,1,H,W): 1 = salient
    dele = x1[None] * (1 - masks)                                    # salient pixels -> baseline 0
    ins = x1[None] * masks                                           # only salient pixels kept
    p_del = _probs(model, dele, target)
    p_ins = _probs(model, ins, target)
    p0 = float(p_del[0])
    return curve_auc(p_del, p0), curve_auc(p_ins, p0), p0


def run_xai(run_dir: str, model_name: str, seed: int, images: np.ndarray, labels: np.ndarray,
            n_images: int = 200, out_csv: str | None = None, device=None) -> pd.DataFrame:
    """Per-image metrics for one (model, seed).  Resumable via out_csv."""
    torch, _ = _torch()
    if out_csv and os.path.exists(out_csv):
        return pd.read_csv(out_csv)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(run_dir, model_name, device)
    sd = D.prepare_seed(labels, seed)
    idx = sample_images(sd.split["test"], n_images, seed)
    tf = D.get_transforms(train=False)
    rng = np.random.default_rng(seed)
    rows = []
    for n, j in enumerate(idx):
        x1 = tf(images[j]).to(device)
        with torch.no_grad():
            logits = model(x1[None]).float()
        pred = int(logits.argmax(1))
        maps = {"gradcam": gradcam(model, x1[None], torch.tensor([pred], device=device))[0],
                "occlusion": occlusion(model, x1, pred),
                "random": rng.random(x1.shape[-2:])}
        for meth, sal in maps.items():
            d_auc, i_auc, p0 = deletion_insertion(model, x1, sal, pred)
            rows.append({"model": model_name, "seed": seed, "idx": int(j), "y": int(labels[j]),
                         "pred": pred, "p0": p0, "method": meth, "deletion_auc": d_auc,
                         "insertion_auc": i_auc, "energy_top10": energy_concentration(sal)})
        if (n + 1) % 50 == 0:
            print(f"  {model_name} seed {seed}: {n + 1}/{len(idx)} images", flush=True)
    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)
    return df


# ----------------------------------------------------------------- summaries
def _wilcoxon_p(a, b) -> float:
    from scipy import stats
    try:
        return float(stats.wilcoxon(a, b).pvalue)
    except ValueError:          # all differences zero
        return 1.0


def summarise(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean ± SD over seeds of the per-seed means; paired comparisons."""
    from scipy import stats
    cols = ["deletion_auc", "insertion_auc", "energy_top10"]
    seed_means = df.groupby(["model", "method", "seed"])[cols].mean().reset_index()
    g = seed_means.groupby(["model", "method"])[cols]
    mean, sd = g.mean(), g.std(ddof=1)
    table = mean.copy().astype(object)
    for c in cols:
        table[c] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(mean[c], sd[c])]
    table = table.reset_index()
    table["n_images_per_seed"] = df.groupby(["model", "method"]).size().values // df.seed.nunique()

    rows = []
    models = [m for m in MODEL_LABELS if m in set(df.model)]
    # (1) between models, same method, same images
    for meth in ("gradcam", "occlusion"):
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                for c in cols:
                    da = df[(df.model == a) & (df.method == meth)].set_index(["seed", "idx"])[c]
                    db = df[(df.model == b) & (df.method == meth)].set_index(["seed", "idx"])[c]
                    j = da.index.intersection(db.index)
                    diff_seed = (da[j] - db[j]).groupby(level=0).mean()
                    w = [_wilcoxon_p(da[j].xs(s), db[j].xs(s)) for s in diff_seed.index]
                    rows.append({"comparison": "model vs model", "method": meth, "a": a, "b": b,
                                 "metric": c, "diff_mean": diff_seed.mean(),
                                 "diff_sd": diff_seed.std(ddof=1),
                                 "ttest_over_seeds_p": stats.ttest_1samp(diff_seed, 0).pvalue,
                                 "wilcoxon_sig_seeds": int(np.sum(np.array(w) < 0.05))})
    # (2) sanity: each explanation vs the random map of the same model and images
    for m in models:
        for meth in ("gradcam", "occlusion"):
            for c in ("deletion_auc", "insertion_auc"):
                da = df[(df.model == m) & (df.method == meth)].set_index(["seed", "idx"])[c]
                db = df[(df.model == m) & (df.method == "random")].set_index(["seed", "idx"])[c]
                j = da.index.intersection(db.index)
                diff_seed = (da[j] - db[j]).groupby(level=0).mean()
                rows.append({"comparison": "method vs random", "method": meth, "a": m, "b": "random",
                             "metric": c, "diff_mean": diff_seed.mean(),
                             "diff_sd": diff_seed.std(ddof=1),
                             "ttest_over_seeds_p": stats.ttest_1samp(diff_seed, 0).pvalue,
                             "wilcoxon_sig_seeds": np.nan})
    return table, pd.DataFrame(rows)


# ----------------------------------------------------------------- Fig. 9 style examples
def pick_examples(labels, seed: int, preds: dict, n_images: int = 200) -> list[int]:
    """One image per DR grade 1-4 from the evaluated sample, plus the first image on
    which the models disagree.  preds: model -> {idx: predicted class}."""
    sd = D.prepare_seed(labels, seed)
    idx = sample_images(sd.split["test"], n_images, seed)
    chosen = []
    for c in (1, 2, 3, 4):
        cand = [int(j) for j in idx if labels[j] == c]
        if cand:
            chosen.append(cand[0])
    for j in idx:
        p = {preds[m].get(int(j)) for m in preds}
        if len(p) > 1 and int(j) not in chosen:
            chosen.append(int(j))
            break
    return chosen


def fig_examples(run_dirs: dict, images, labels, example_idx: list[int], path: str,
                 method: str = "gradcam", device=None) -> None:
    """Rows = images; columns = original + one heat-map per model, with T/P, Conf, H
    (MC-averaged, as in the tables) coloured green (correct) or red (wrong)."""
    import matplotlib.pyplot as plt
    import cv2
    from . import plotstyle
    torch, _ = _torch()
    plotstyle.apply()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = D.get_transforms(train=False)
    models = [m for m in MODEL_LABELS if m in run_dirs]
    mc = {}
    for m in models:
        z = np.load(os.path.join(run_dirs[m], "preds_test.npz"))
        s = M.mc_summary(z["mc_logits"])
        mc[m] = {int(i): (int(p.argmax()), float(p.max()), float(h))
                 for i, p, h in zip(z["idx"], s["p"], s["pred_entropy"])}
    nets = {m: load_model(run_dirs[m], m, device) for m in models}
    nrow, ncol = len(example_idx), 1 + len(models)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.55 * nrow))
    axes = np.atleast_2d(axes)
    for r, j in enumerate(example_idx):
        img = images[j]
        ax = axes[r, 0]
        ax.imshow(img)
        ax.set_title(f"Original\nTrue grade: {labels[j]} ({D.CLASS_NAMES[labels[j]]})", fontsize=10)
        x1 = tf(img).to(device)
        for c, m in enumerate(models, start=1):
            net = nets[m]
            with torch.no_grad():
                pred_det = int(net(x1[None]).argmax(1))
            if method == "gradcam":
                sal = gradcam(net, x1[None], torch.tensor([pred_det], device=device))[0]
            else:
                sal = occlusion(net, x1, pred_det)
            heat = cv2.applyColorMap((sal * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
            over = cv2.addWeighted(img, 0.55, heat, 0.45, 0)
            p, conf, h = mc[m][int(j)]
            ax = axes[r, c]
            ax.imshow(over)
            col = plotstyle.CORRECT if p == labels[j] else "#d62728"
            ax.set_title(f"{MODEL_LABELS[m]}\nT: {labels[j]} | P: {p} | Conf: {conf:.2f} | H: {h:.2f}",
                         fontsize=9.5, color=col)
        for ax in axes[r]:
            ax.axis("off")
    name = {"gradcam": "Grad-CAM", "occlusion": "Occlusion"}[method]
    fig.suptitle(f"{name} explanations of the three models on the same test images", fontweight="bold",
                 y=1.0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_xai_bars(df: pd.DataFrame, path: str) -> None:
    """Deletion / insertion / energy: mean ± SD over seeds, per model and method."""
    import matplotlib.pyplot as plt
    from . import plotstyle
    plotstyle.apply()
    sm = df.groupby(["model", "method", "seed"])[["deletion_auc", "insertion_auc",
                                                    "energy_top10"]].mean().reset_index()
    models = [m for m in MODEL_LABELS if m in set(df.model)]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    w = 0.26
    for ax, c, t in zip(axes, ["deletion_auc", "insertion_auc", "energy_top10"],
                        ["Deletion AUC (lower = better)", "Insertion AUC (higher = better)",
                         "Energy in top-10 % pixels"]):
        for k, m in enumerate(models):
            g = sm[sm.model == m].groupby("method")[c]
            mu, sdv = g.mean().reindex(METHODS), g.std(ddof=1).reindex(METHODS)
            ax.bar(np.arange(3) + (k - 1) * w, mu, w, yerr=sdv, capsize=3,
                   color=plotstyle.MODEL_COLORS[m], label=MODEL_LABELS[m])
        ax.set_xticks(range(3), ["Grad-CAM", "Occlusion", "Random"])
        ax.set_title(t)
    axes[0].legend(fontsize=9)
    plotstyle.panel_labels(fig, axes, y=-0.12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

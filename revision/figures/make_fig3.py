"""Fig. 3 for the revision: three models, shared head, in the style of the original Fig. 3."""
import sys

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, Rectangle

out = sys.argv[1]
plt.rcParams.update({"font.family": "Liberation Serif", "font.weight": "bold"})

fig = plt.figure(figsize=(11, 13.0))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 110)
ax.set_ylim(0, 130)
ax.axis("off")
LW = 1.4


def box(x0, y0, x1, y1, title, sub=None, tsize=13, ssize=10.5, dashed=False):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=True, fc="white", ec="black", lw=LW,
                           ls="--" if dashed else "-"))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if sub:
        ax.text(cx, cy + 1.25, title, ha="center", va="center", fontsize=tsize)
        ax.text(cx, cy - 1.55, sub, ha="center", va="center", fontsize=ssize, linespacing=1.15)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=tsize)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=LW, color="black", mutation_scale=14,
                                shrinkA=0, shrinkB=0))


def line(xs, ys, ls="-"):
    ax.plot(xs, ys, color="black", lw=LW, ls=ls)


def brace(x, y0, y1, label):
    """Left curly brace '{' spanning y0..y1 with a label to its left."""
    ym = (y0 + y1) / 2
    w = 1.6
    path_y = [y1, y1, ym + 0.6, ym, ym - 0.6, y0, y0]
    path_x = [x + w, x + w * 0.35, x + w * 0.35, x, x + w * 0.35, x + w * 0.35, x + w]
    from scipy.interpolate import make_interp_spline  # smooth brace
    import numpy as np
    t = np.linspace(0, 1, len(path_x))
    tt = np.linspace(0, 1, 200)
    k = 2
    bx = make_interp_spline(t, path_x, k=k)(tt)
    by = make_interp_spline(t, path_y, k=k)(tt)
    ax.plot(bx, by, color="black", lw=LW)
    ax.text(x - 0.8, ym, label, ha="right", va="center", fontsize=13, linespacing=1.15)


# ---------------------------------------------------------------- input + preprocessing
ax.text(10.5, 127.2, "Input image\n224×224×3", ha="center", va="center", fontsize=13)
ax.add_patch(Rectangle((3.5, 110.0), 14, 14, fill=False, ec="black", lw=LW))
img = mpimg.imread(__import__("os").path.join(__import__("os").path.dirname(__file__), "input_thumb.png"))
ax.imshow(img, extent=(4.3, 16.7, 110.8, 123.2), zorder=2)
box(26, 110.5, 104, 123.5, "Preprocessing (identical for all models)",
    "Crop black border  •  Resize to 224×224  •  Ben Graham contrast  •  CLAHE (L channel)\n"
    "ImageNet mean/std normalisation", ssize=11)
arrow(17.5, 117, 26, 117)

# ---------------------------------------------------------------- three branches
cols = {"a": (18, 43), "b": (47, 72), "c": (76, 101)}
cx = {k: (v[0] + v[1]) / 2 for k, v in cols.items()}
line([65, 65], [110.5, 107.5])
line([cx["a"], cx["c"]], [107.5, 107.5])
for k in cols:
    line([cx[k], cx[k]], [107.5, 104.2])
    arrow(cx[k], 101.6, cx[k], 100.0)

heads = {"a": "(a) DenseNet121 + Adaptive CBAM", "b": "(b) DenseNet121 (baseline)",
         "c": "(c) Swin-Tiny"}
for k, (x0, x1) in cols.items():
    ax.text(cx[k], 102.9, heads[k], ha="center", va="center", fontsize=11.5, zorder=6,
            bbox=dict(fc="white", ec="none", pad=1.2))

# backbones
box(*cols["a"][:1], 90, cols["a"][1], 100, "DenseNet121 Backbone", "(pretrained on ImageNet)")
box(cols["b"][0], 90, cols["b"][1], 100, "DenseNet121 Backbone", "(pretrained on ImageNet)")
box(cols["c"][0], 90, cols["c"][1], 100, "Swin-Tiny Backbone",
    "(pretrained on ImageNet)\npatch 4, window 7, drop-path 0.1*", ssize=10)

# (a) attention branch
box(cols["a"][0], 81, cols["a"][1], 86.5, "Batch Normalization")
box(cols["a"][0], 70.5, cols["a"][1], 77.5, "Adaptive CBAM",
    "channel + spatial attention,\nadaptive scaling (per-sample variance)", ssize=10)
box(cols["a"][0], 61.0, cols["a"][1], 68.0, "Adaptive CBAM",
    "channel + spatial attention,\nadaptive scaling (per-sample variance)", ssize=10)
arrow(cx["a"], 90, cx["a"], 86.5)
arrow(cx["a"], 81, cx["a"], 77.5)
arrow(cx["a"], 70.5, cx["a"], 68.0)

# (c) swin final norm
box(cols["c"][0], 72, cols["c"][1], 77.5, "Layer Normalization")
arrow(cx["c"], 90, cx["c"], 77.5)

# pooling
for k in cols:
    box(cols[k][0], 53, cols[k][1], 58.5, "Global Average Pooling")
arrow(cx["a"], 61.0, cx["a"], 58.5)
arrow(cx["b"], 90, cx["b"], 58.5)
arrow(cx["c"], 72, cx["c"], 58.5)
for k, d in [("a", "1024-d"), ("b", "1024-d"), ("c", "768-d")]:
    ax.text(cx[k] + 1.0, 50.9, d, ha="left", va="center", fontsize=11)

# merge
for k in cols:
    line([cx[k], cx[k]], [53, 49.3])
line([cx["a"], cx["c"]], [49.3, 49.3])
arrow(52, 49.3, 52, 46.5)

# braces (left)
brace(15.5, 90, 100, "Feature\nextraction")
brace(15.5, 61.0, 77.5, "Attention\nmechanism\n(model a)")

# ---------------------------------------------------------------- shared head
hx0, hx1 = 35, 69
box(hx0, 41, hx1, 46.5, "Dense", "(256, ReLU)")
box(hx0, 29.5, hx1, 37.5, "MC Dropout (p = 0.3)",
    "• the only stochastic layer\n• active at inference (T = 25 passes)", ssize=10.5)
box(hx0, 20, hx1, 25.5, "Dense", "(5 classes)")
box(hx0, 10.5, hx1, 16.5, "Softmax with temperature T",
    "(T fitted on the validation set)", ssize=10.5)
arrow(52, 41, 52, 37.5)
arrow(52, 29.5, 52, 25.5)
arrow(52, 20, 52, 16.5)
brace(32.5, 20, 46.5, "Shared head\n(identical for\nall models)")
brace(32.5, 10.5, 16.5, "Calibration")

# ---------------------------------------------------------------- prediction
px0, px1 = 80, 101
ax.add_patch(Rectangle((px0, 9.5), px1 - px0, 37.0, fill=False, ec="black", lw=LW))
ax.text((px0 + px1) / 2, 43.6, "Prediction", ha="center", va="center", fontsize=14)
for i, c in enumerate(["No DR", "Mild", "Moderate", "Severe", "Proliferative"]):
    y = 37.2 - i * 5.6
    box(px0 + 2.2, y - 2.0, px1 - 2.2, y + 2.0, c, tsize=12)
arrow(hx1, 13.5, px0, 13.5)
ax.text((px0 + px1) / 2, 6.6, "mean probability, confidence,\npredictive entropy, mutual information",
        ha="center", va="center", fontsize=10, linespacing=1.15)

# ---------------------------------------------------------------- training note
ax.add_patch(Rectangle((3.5, 0.6), 100.5, 3.6, fill=False, ec="black", lw=LW, ls="--"))
ax.text(53.75, 2.4,
        "Two-stage training, identical for all models:  Stage 1 – backbone frozen (lr 1e-4, ≤ 10 epochs);  "
        "Stage 2 – full fine-tuning (lr 1e-5, ≤ 20 epochs);  focal loss (γ = 2), AdamW",
        ha="center", va="center", fontsize=9.6)
ax.text(101, 88.6, "* training only", ha="right", va="center", fontsize=9, style="italic")

fig.savefig(out + ".png", dpi=300)
fig.savefig(out + ".pdf")
print("saved", out)

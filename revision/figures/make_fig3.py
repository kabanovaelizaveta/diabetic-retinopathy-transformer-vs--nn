"""Fig. 3 for the revision: three models, shared head (compact layout, style of the original Fig. 3)."""
import os
import sys

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.interpolate import make_interp_spline

out = sys.argv[1]
THUMB = os.environ.get("FIG3_THUMB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "input_thumb.png"))
plt.rcParams.update({"font.family": "Liberation Serif", "font.weight": "bold"})

fig = plt.figure(figsize=(9.0, 8.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 104)
ax.set_ylim(1.5, 101)
ax.axis("off")
LW = 1.2
T, S = 11.5, 9.3


def box(x0, y0, x1, y1, title, sub=None, tsize=T, ssize=S):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="white", ec="black", lw=LW))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if sub:
        nl = sub.count("\n")
        ax.text(cx, cy + 1.0 + 0.55 * nl, title, ha="center", va="center", fontsize=tsize)
        ax.text(cx, cy - 1.15 - 0.2 * nl, sub, ha="center", va="center", fontsize=ssize,
                linespacing=1.1)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=tsize)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=LW, color="black", mutation_scale=11,
                                shrinkA=0, shrinkB=0))


def line(xs, ys):
    ax.plot(xs, ys, color="black", lw=LW)


def brace(x, y0, y1, label):
    ym, w = (y0 + y1) / 2, 1.3
    px = [x + w, x + w * 0.35, x + w * 0.35, x, x + w * 0.35, x + w * 0.35, x + w]
    py = [y1, y1, ym + 0.5, ym, ym - 0.5, y0, y0]
    t, tt = np.linspace(0, 1, 7), np.linspace(0, 1, 200)
    ax.plot(make_interp_spline(t, px, k=2)(tt), make_interp_spline(t, py, k=2)(tt),
            color="black", lw=LW)
    ax.text(x - 0.7, ym, label, ha="right", va="center", fontsize=T, linespacing=1.1)


# input + preprocessing
ax.text(9, 98.6, "Input image 224×224×3", ha="center", va="center", fontsize=10)
ax.add_patch(Rectangle((3, 84.5), 12, 12, fill=False, ec="black", lw=LW))
ax.imshow(mpimg.imread(THUMB), extent=(3.6, 14.4, 85.1, 95.9), zorder=2)
box(20, 86.5, 101, 94.5, "Preprocessing (identical for all models)",
    "Crop  →  Resize 224×224  →  Ben Graham contrast  →  CLAHE  →  ImageNet normalisation")
arrow(15, 90.5, 20, 90.5)

# three branches
cols = {"a": (17, 41), "b": (45, 69), "c": (73, 97)}
cx = {k: (v[0] + v[1]) / 2 for k, v in cols.items()}
heads = {"a": "(a) DenseNet121 + Adaptive CBAM", "b": "(b) DenseNet121 (baseline)",
         "c": "(c) Swin-Tiny"}
line([60.5, 60.5], [86.5, 84.0])
line([cx["a"], cx["c"]], [84.0, 84.0])
for k in cols:
    line([cx[k], cx[k]], [84.0, 82.4])
    ax.text(cx[k], 81.2, heads[k], ha="center", va="center", fontsize=10)
    arrow(cx[k], 80.1, cx[k], 78.5)
for k, name in [("a", "DenseNet121 Backbone"), ("b", "DenseNet121 Backbone"),
                ("c", "Swin-Tiny Backbone")]:
    box(cols[k][0], 72.5, cols[k][1], 78.5, name, "(pretrained on ImageNet)")

box(cols["a"][0], 66.0, cols["a"][1], 70.0, "Batch Normalization")
box(cols["a"][0], 57.5, cols["a"][1], 63.5, "Adaptive CBAM",
    "(channel + spatial attention,\nadaptive scaling)", ssize=8.8)
box(cols["a"][0], 49.0, cols["a"][1], 55.0, "Adaptive CBAM",
    "(channel + spatial attention,\nadaptive scaling)", ssize=8.8)
arrow(cx["a"], 72.5, cx["a"], 70.0)
arrow(cx["a"], 66.0, cx["a"], 63.5)
arrow(cx["a"], 57.5, cx["a"], 55.0)
box(cols["c"][0], 59.0, cols["c"][1], 63.0, "Layer Normalization")
arrow(cx["c"], 72.5, cx["c"], 63.0)

box(cols["a"][0], 41.0, cols["c"][1], 45.0, "Global Average Pooling")
arrow(cx["a"], 49.0, cx["a"], 45.0)
arrow(cx["b"], 72.5, cx["b"], 45.0)
arrow(cx["c"], 59.0, cx["c"], 45.0)
for k, d in [("a", "7×7×1024"), ("b", "7×7×1024"), ("c", "7×7×768")]:
    ax.text(cx[k] + 0.8, 47.0, d, ha="left", va="center", fontsize=9)

brace(14.5, 72.5, 78.5, "Feature\nextraction")
brace(14.5, 49.0, 63.5, "Attention\nmechanism")

# shared head
hx0, hx1, hc = 33, 67, 50
arrow(hc, 41.0, hc, 37.5)
ax.text(hc + 0.8, 39.25, "1024-d / 768-d", ha="left", va="center", fontsize=9)
box(hx0, 32.5, hx1, 37.5, "Dense", "(256, ReLU)")
box(hx0, 25.0, hx1, 30.0, "MC Dropout", "(active at inference, 25 passes)")
box(hx0, 17.5, hx1, 22.5, "Dense", "(5 classes)")
box(hx0, 10.5, hx1, 15.0, "Temperature-scaled Softmax")
arrow(hc, 32.5, hc, 30.0)
arrow(hc, 25.0, hc, 22.5)
arrow(hc, 17.5, hc, 15.0)
brace(30.5, 17.5, 37.5, "Shared head\n(identical for\nall models)")
brace(30.5, 10.5, 15.0, "Calibration")

# prediction
px0, px1 = 77, 97
ax.add_patch(Rectangle((px0, 9.0), px1 - px0, 28.5, fill=False, ec="black", lw=LW))
ax.text((px0 + px1) / 2, 35.0, "Prediction", ha="center", va="center", fontsize=12)
for i, c in enumerate(["No DR", "Mild", "Moderate", "Severe", "Proliferative"]):
    y = 30.2 - i * 4.6
    box(px0 + 2.0, y - 1.6, px1 - 2.0, y + 1.6, c, tsize=10.5)
arrow(hx1, 12.75, px0, 12.75)

# training note
ax.add_patch(Rectangle((3, 2.5), 98, 4.0, fill=False, ec="black", lw=LW, ls="--"))
ax.text(52, 4.5, "Training (identical for all models):  focal loss + AdamW;  "
        "Stage 1 – frozen backbone  →  Stage 2 – full fine-tuning",
        ha="center", va="center", fontsize=10)

fig.savefig(out + ".png", dpi=300)
fig.savefig(out + ".pdf")
print("saved", out)

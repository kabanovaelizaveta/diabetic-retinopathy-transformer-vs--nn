"""Identical two-stage training for all three models, resumable on Colab.

Stage 1: backbone frozen, neck + head trained   (lr 1e-4, <= 10 epochs)
Stage 2: whole network fine-tuned               (lr 1e-5, <= 20 epochs)
Both: AdamW (wd 1e-2), focal loss (gamma 2), batch 32, AMP,
      ReduceLROnPlateau(val loss, factor .5, patience 2),
      early stopping on val loss (patience 5).
Model selection: best validation QWK over both stages.  The TEST set is not
touched here.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score

from . import data as D
from .models import DRModel, enable_mc_dropout


@dataclass
class Config:
    model: str
    seed: int
    out_dir: str
    batch_size: int = 32
    dropout: float = 0.3
    drop_path: float = 0.1
    focal_gamma: float = 2.0
    weight_decay: float = 1e-2
    stages: list = field(default_factory=lambda: [
        {"name": "stage1", "lr": 1e-4, "epochs": 10, "train_backbone": False},
        {"name": "stage2", "lr": 1e-5, "epochs": 20, "train_backbone": True},
    ])
    es_patience: int = 5
    lr_patience: int = 2
    mc_passes: int = 25
    num_workers: int = 2
    smoke_test: bool = False          # 3 batches per epoch, 1 epoch per stage


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits.float(), target, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _loader(ds, cfg: Config, shuffle: bool, seed: int):
    workers = 0 if cfg.smoke_test else cfg.num_workers
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=torch.cuda.is_available(), generator=g, drop_last=False,
        worker_init_fn=lambda w: np.random.seed(seed + w))


@torch.no_grad()
def _validate(model, loader, crit, device, max_batches=None):
    model.eval()
    losses, ys, ps = [], [], []
    for b, (x, y, _) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
        losses.append(crit(logits, y).item() * len(y))
        ys.append(y.cpu().numpy())
        ps.append(logits.argmax(1).cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return {"val_loss": float(np.sum(losses) / len(y)),
            "val_qwk": float(cohen_kappa_score(y, p, weights="quadratic")),
            "val_acc": float((y == p).mean())}


def train(cfg: Config, images: np.ndarray, labels: np.ndarray) -> str:
    """Train one (model, seed).  Returns the run directory.  Re-running the
    same call resumes from the last finished epoch."""
    run_dir = os.path.join(cfg.out_dir, f"{cfg.model}_seed{cfg.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)
    if os.path.exists(os.path.join(run_dir, "DONE")):
        print(f"[{run_dir}] already finished - skipping training")
        return run_dir

    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not cfg.smoke_test:
        raise RuntimeError("Full training needs a GPU (Runtime -> Change runtime type -> T4 GPU).")
    print(f"device: {device}", flush=True)
    sd = D.prepare_seed(labels, cfg.seed)
    D.split_report(sd.split, labels, sd.train_os).to_csv(os.path.join(run_dir, "split_report.csv"),
                                                         index=False)
    train_dl = _loader(D.make_dataset(images, labels, sd.train_os, train=True), cfg, True, cfg.seed)
    val_dl = _loader(D.make_dataset(images, labels, sd.split["val"], train=False), cfg, False, cfg.seed)

    model = DRModel(cfg.model, dropout=cfg.dropout, drop_path=cfg.drop_path).to(device)
    crit = FocalLoss(cfg.focal_gamma)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    max_b = 3 if cfg.smoke_test else None

    # ---------------- resume state ----------------
    last_path, best_path = os.path.join(run_dir, "last.pt"), os.path.join(run_dir, "best.pt")
    state = {"stage_idx": 0, "epoch": 0, "best_qwk": -1.0, "history": []}
    ckpt = None
    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        state = ckpt["state"]
        print(f"Resuming from stage {state['stage_idx'] + 1}, epoch {state['epoch']}")

    for si in range(state["stage_idx"], len(cfg.stages)):
        st = cfg.stages[si]
        model.set_backbone_trainable(st["train_backbone"])
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=st["lr"], weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=0.5,
                                                           patience=cfg.lr_patience, min_lr=1e-7)
        es_best, es_wait = float("inf"), 0
        if ckpt is not None and ckpt["state"]["stage_idx"] == si and "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
            sched.load_state_dict(ckpt["sched"])
            scaler.load_state_dict(ckpt["scaler"])
            es_best, es_wait = ckpt["es"]
        n_epochs = 1 if cfg.smoke_test else st["epochs"]

        for ep in range(state["epoch"], n_epochs):
            model.train()
            t0, tot, n = time.time(), 0.0, 0
            for b, (x, y, _) in enumerate(train_dl):
                if max_b and b >= max_b:
                    break
                x, y = x.to(device, non_blocking=True), y.to(device)
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    loss = crit(model(x), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += loss.item() * len(y)
                n += len(y)
                if cfg.smoke_test or (b + 1) % 50 == 0:
                    print(f"    batch {b + 1}/{len(train_dl)}  loss {loss.item():.4f}  "
                          f"{time.time() - t0:.0f}s", flush=True)
            m = _validate(model, val_dl, crit, device, max_b)
            sched.step(m["val_loss"])
            rec = {"stage": st["name"], "epoch": ep + 1, "train_loss": tot / max(n, 1), **m,
                   "lr": opt.param_groups[0]["lr"], "sec": round(time.time() - t0, 1)}
            state["history"].append(rec)
            print(" | ".join(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                             for k, v in rec.items()))
            if m["val_qwk"] > state["best_qwk"]:
                state["best_qwk"] = m["val_qwk"]
                torch.save({"model": model.state_dict(), "stage": st["name"], "epoch": ep + 1,
                            "val_qwk": m["val_qwk"]}, best_path)
                print(f"  -> new best val QWK {m['val_qwk']:.4f} saved")
            if m["val_loss"] < es_best:
                es_best, es_wait = m["val_loss"], 0
            else:
                es_wait += 1
            state["epoch"] = ep + 1
            stop = es_wait >= cfg.es_patience
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                        "es": (es_best, es_wait), "state": state}, last_path)
            pd.DataFrame(state["history"]).to_csv(os.path.join(run_dir, "history.csv"), index=False)
            if stop:
                print(f"  early stopping in {st['name']} after epoch {ep + 1}")
                break
        # next stage starts from the current weights, fresh optimiser
        state["stage_idx"], state["epoch"] = si + 1, 0
        ckpt = None
        torch.save({"model": model.state_dict(), "state": state}, last_path)

    open(os.path.join(run_dir, "DONE"), "w").close()
    return run_dir


# ---------------------------------------------------------------------------
# Predictions used by every later analysis (no metric is computed here)
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(cfg: Config, images: np.ndarray, labels: np.ndarray, parts=("val", "test")) -> None:
    """Saves, for each partition, deterministic logits and T MC-Dropout logits
    from the best checkpoint:  preds_<part>.npz with
      idx (N,), y (N,), logits (N,5), mc_logits (T,N,5), features_dim
    The backbone is deterministic, so features are computed once and only the
    head is sampled T times - identical MC procedure for every model."""
    run_dir = os.path.join(cfg.out_dir, f"{cfg.model}_seed{cfg.seed}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(cfg.seed)
    sd = D.prepare_seed(labels, cfg.seed)
    model = DRModel(cfg.model, dropout=cfg.dropout, pretrained=False).to(device)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    for part in parts:
        idx = sd.split[part]
        dl = _loader(D.make_dataset(images, labels, idx, train=False), cfg, False, cfg.seed)
        model.eval()
        feats = []
        for b, (x, _, _) in enumerate(dl):
            if cfg.smoke_test and b >= 3:
                break
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                feats.append(model.features(x.to(device)).float())
        feats = torch.cat(feats)
        n = len(feats)
        logits = model.head(feats).cpu().numpy()
        enable_mc_dropout(model)
        mc = np.stack([model.head(feats).cpu().numpy() for _ in range(cfg.mc_passes)])
        model.eval()
        np.savez(os.path.join(run_dir, f"preds_{part}.npz"), idx=idx[:n], y=labels[idx][:n],
                 logits=logits, mc_logits=mc, best_stage=ck["stage"], best_epoch=ck["epoch"])
        print(f"[{part}] saved {n} predictions; det acc = "
              f"{(logits.argmax(1) == labels[idx][:n]).mean():.4f}")

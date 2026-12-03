"""Data pipeline for the revision.

Order of operations (answers Reviewer 1 / Reviewer 2, point 1):
  1. Preprocess the 3,662 ORIGINAL APTOS images once (crop -> resize 224 ->
     Ben Graham contrast -> CLAHE) and cache them as one uint8 array.
  2. For every seed, split the ORIGINAL images (stratified) into
     train / val / test = 70 / 15 / 15.  No augmented image exists yet.
  3. Oversample minority classes in the TRAIN part only, by repeating
     training indices; each repeat receives a fresh random augmentation on the
     fly.  Val and test keep their natural class distribution and are never
     augmented.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

IMG_SIZE = 224
NUM_CLASSES = 5
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# 1. Preprocessing (identical to the original paper pipeline)
# ---------------------------------------------------------------------------
def crop_image_from_gray(img: np.ndarray, tol: int = 7) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not mask.any():
        return img
    rows, cols = mask.any(1), mask.any(0)
    return img[np.ix_(rows, cols)]


def preprocess(img_rgb: np.ndarray, size: int = IMG_SIZE,
               ben_sigma: float = 10.0, clahe_clip: float = 2.0,
               clahe_tile: int = 8) -> np.ndarray:
    """crop black border -> resize -> Ben Graham (4*img - 4*blur + 128) -> CLAHE on L."""
    img = crop_image_from_gray(img_rgb)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(img, (0, 0), sigmaX=ben_sigma)
    img = cv2.addWeighted(img, 4, blur, -4, 128)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_tile, clahe_tile)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def build_cache(labels_csv: str, image_dir: str, out_npz: str,
                already_preprocessed: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Read every original image once, preprocess and store in a single .npz.

    already_preprocessed=True only resizes check images that were produced by
    the identical preprocessing earlier (e.g. folder train_images_proc_v2).
    """
    df = pd.read_csv(labels_csv)[["id_code", "diagnosis"]]
    imgs = np.zeros((len(df), IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    missing = []
    for i, code in enumerate(df.id_code):
        p = os.path.join(image_dir, f"{code}.png")
        bgr = cv2.imread(p)
        if bgr is None:
            missing.append(code)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if already_preprocessed:
            if rgb.shape[:2] != (IMG_SIZE, IMG_SIZE):
                rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            imgs[i] = rgb
        else:
            imgs[i] = preprocess(rgb)
        if verbose and (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(df)}")
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[:5]}")
    np.savez(out_npz, images=imgs, id_code=df.id_code.values, label=df.diagnosis.values)
    return df


def load_cache(npz_path: str):
    z = np.load(npz_path, allow_pickle=True)
    return z["images"], z["label"].astype(np.int64), z["id_code"]


# ---------------------------------------------------------------------------
# 2. Split on ORIGINAL images
# ---------------------------------------------------------------------------
def make_split(labels: np.ndarray, seed: int, val_frac: float = 0.15,
               test_frac: float = 0.15) -> dict[str, np.ndarray]:
    idx = np.arange(len(labels))
    trval, test = train_test_split(idx, test_size=test_frac, stratify=labels,
                                   random_state=seed)
    rel_val = val_frac / (1.0 - test_frac)
    train, val = train_test_split(trval, test_size=rel_val, stratify=labels[trval],
                                  random_state=seed)
    split = {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}
    # hard guarantee: no image in two partitions
    assert not (set(split["train"]) & set(split["val"]))
    assert not (set(split["train"]) & set(split["test"]))
    assert not (set(split["val"]) & set(split["test"]))
    assert sum(len(v) for v in split.values()) == len(labels)
    return split


# ---------------------------------------------------------------------------
# 3. Oversampling of the TRAIN partition only
# ---------------------------------------------------------------------------
def oversample(train_idx: np.ndarray, labels: np.ndarray, seed: int) -> np.ndarray:
    """Repeat minority-class training indices until every class matches the
    largest one.  Returns indices into the ORIGINAL array, so every sample can
    only ever point at a training image."""
    rng = np.random.default_rng(seed)
    y = labels[train_idx]
    target = np.bincount(y, minlength=NUM_CLASSES).max()
    out = []
    for c in range(NUM_CLASSES):
        cls = train_idx[y == c]
        extra = rng.choice(cls, size=target - len(cls), replace=True) if target > len(cls) else []
        out.append(np.concatenate([cls, np.asarray(extra, dtype=cls.dtype)]))
    out = np.concatenate(out)
    rng.shuffle(out)
    return out


def split_report(split: dict, labels: np.ndarray, oversampled: np.ndarray) -> pd.DataFrame:
    rows = []
    for part in ["train", "val", "test"]:
        cnt = np.bincount(labels[split[part]], minlength=NUM_CLASSES)
        rows.append({"partition": part, "kind": "original", **dict(zip(CLASS_NAMES, cnt)),
                     "total": cnt.sum()})
    cnt = np.bincount(labels[oversampled], minlength=NUM_CLASSES)
    orig = np.bincount(labels[split["train"]], minlength=NUM_CLASSES)
    rows.append({"partition": "train", "kind": "after oversampling (originals + augmented repeats)",
                 **dict(zip(CLASS_NAMES, cnt)), "total": cnt.sum()})
    rows.append({"partition": "train", "kind": "augmented repeats only",
                 **dict(zip(CLASS_NAMES, cnt - orig)), "total": (cnt - orig).sum()})
    return pd.DataFrame(rows)


def save_split(path: str, split: dict, id_codes: np.ndarray, seed: int) -> None:
    payload = {"seed": seed, **{k: [str(id_codes[i]) for i in v] for k, v in split.items()}}
    with open(path, "w") as f:
        json.dump(payload, f)


@dataclass
class SplitData:
    split: dict
    train_os: np.ndarray


def prepare_seed(labels: np.ndarray, seed: int) -> SplitData:
    split = make_split(labels, seed)
    return SplitData(split=split, train_os=oversample(split["train"], labels, seed))


# ---------------------------------------------------------------------------
# 4. Torch dataset (imported lazily so the module works without torch)
# ---------------------------------------------------------------------------
def get_transforms(train: bool):
    from torchvision.transforms import v2 as T
    import torch
    base_end = [T.ToDtype(torch.float32, scale=True),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([T.ToImage()] + base_end)
    return T.Compose([
        T.ToImage(),
        T.RandomHorizontalFlip(0.5),
        T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        T.ColorJitter(brightness=0.2),
        *base_end,
    ])


def make_dataset(images: np.ndarray, labels: np.ndarray, indices: np.ndarray, train: bool):
    import torch
    from torch.utils.data import Dataset

    tf = get_transforms(train)

    class _DS(Dataset):
        def __len__(self):
            return len(indices)

        def __getitem__(self, i):
            j = int(indices[i])
            return tf(images[j]), torch.tensor(labels[j]), j

    return _DS()

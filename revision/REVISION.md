# Revision checklist — BMC Medical Imaging, submission 75077351

Code lives in `revision/` (branch `revision`). Colab notebooks: `revision/notebooks/`.
Everything produced on Colab is written to `MyDrive/Blindness-Detection/revision/`.

## Status

| # | Step | Reviewer points | Status |
|---|------|-----------------|--------|
| 1 | Split originals 70/15/15 per seed, oversample train only, split report | Ed.1, R1 data, R2.1 | ✅ done |
| 2 | One PyTorch pipeline for all models; same head, same MC-Dropout layer (p = 0.3), same 2-stage schedule; clean val/test | Ed.2, R2.4 | ✅ done |
| 3 | DenseNet121 without CBAM baseline | Ed.2, R2.4 | ✅ code |
| 4 | Calibration & uncertainty: ECE (15 bins), Brier, NLL, temp. scaling, predictive/expected entropy, MI, AUROC-err, AURC; RS written as implemented | Ed.4, R1 RS, R2.3, R2.7 | ✅ code |
| 5 | Training runs: 3 models × 5 seeds | Ed.5, R2.6 | ✅ done (4 Dec) |
| 6 | Analysis notebook: test metrics, mean ± SD, bootstrap CIs, McNemar / paired bootstrap / DeLong, raw-count confusion matrices, all figures from the same runs | Ed.3, Ed.5, R1 CM, R2.2, R2.6 | ✅ done (5 Dec); figures restyled + T fitted on MC probabilities (14 Dec) → re-run `02_analysis` |
| 7 | Explainability: same methods for all models (Grad-CAM + occlusion), class-prob deletion/insertion normalised by initial confidence, same N, mean ± SD, paired tests, top-k stated | R2.5 | ✅ code · ⏳ run `03_explainability` |
| 8 | External validation (Messidor-2 or IDRiD) | Ed.1, R1, R2.1 | ⏳ optional |
| 9 | Manuscript fixes + response letter | all | ⏳ |

## Validation results (5 seeds, mean ± SD) — model selection only, not for the paper

| Model | QWK | Acc | macro-F1 | ECE raw → temp |
|---|---|---|---|---|
| DenseNet121 + ACBAM | 0.876 ± 0.012 | 0.803 ± 0.022 | 0.659 ± 0.037 | 0.079 → 0.048 |
| DenseNet121 | 0.882 ± 0.004 | 0.804 ± 0.014 | 0.656 ± 0.014 | 0.096 → 0.042 |
| Swin-Tiny | 0.893 ± 0.017 | 0.811 ± 0.017 | 0.667 ± 0.024 | 0.072 → 0.036 |

All temperatures < 1 (under-confident). ACBAM seed 0 selected a stage-1 checkpoint.

## Protocol decisions (to be written in Methods)

* Split: stratified, on the 3,662 originals, train/val/test = 70/15/15 (2,562 / 550 / 550). A different split per seed; all models share the split of a given seed.
* Oversampling: minority classes repeated in **train only** up to the majority count (1,263 per class → 6,315 samples), each repeat gets a fresh random augmentation. Val/test: natural distribution, no augmentation.
* Preprocessing: crop black border (threshold 7) → resize 224 (INTER_AREA) → Ben Graham (σ = 10, 4·I − 4·blur + 128) → CLAHE on L channel (clip 2.0, tile 8×8) → ImageNet mean/std normalisation for every model.
* Train augmentation: horizontal flip p = 0.5, rotation ±10°, shift ±10 %, zoom 0.9–1.1, brightness ±20 %.
* Head (all models): Linear(F, 256) → ReLU → Dropout(0.3) → Linear(256, 5).
* Stage 1: backbone frozen, lr 1e-4, ≤ 10 epochs. Stage 2: full fine-tuning, lr 1e-5, ≤ 20 epochs. AdamW (wd 0.01), focal loss γ = 2, batch 32, ReduceLROnPlateau (×0.5, patience 2), early stopping on val loss (patience 5). Checkpoint: best val QWK.
* Swin drop-path 0.1 during training only; inactive at inference.
* MC-Dropout: T = 25 passes, **only the head Dropout** active, all other layers in eval mode (incl. BatchNorm/LayerNorm/drop-path).
* Temperature scaling: one scalar T per model and seed, fitted on validation by minimising the NLL of the MC-averaged predictive distribution (bounded search over log T ∈ [−3, 3]), applied to all 25 MC passes on test.
* Explainability: Grad-CAM (last spatial map; after ACBAM) and occlusion (32×32 grey patch, stride 32) + random reference; deletion/insertion in 20 steps of 5 %, probability of the predicted class normalised by its initial value, baseline = ImageNet mean colour; energy = share of saliency mass in the top-10 % pixels; 200 test images per seed, identical for all models; Wilcoxon per seed + t-test over seeds.
* Adaptive CBAM: variance factor per sample (old code used the batch), standard single sigmoid in channel attention.

## Changes vs. the submitted code (for the response letter)

1. Oversampling moved after the split; separate untouched test set.
2. Swin validation no longer uses training augmentation.
3. Same normalisation, head, dropout, MC procedure and fine-tuning for both families; Keras CNN ported to PyTorch.
4. Uncertainty "variance" computed across MC passes and averaged over classes for both models (old Swin code summed over classes → 5× larger).
5. Explainability metrics previously computed on the Swin stage-1 checkpoint; now always on the selected checkpoint.

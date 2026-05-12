# Uncertainty-Aware Comparison of CNN and Swin Transformer Architectures for Diabetic Retinopathy Classification

## Overview

This repository presents an uncertainty-aware comparative analysis of convolutional neural networks (CNNs) and Vision Transformer architectures for diabetic retinopathy (DR) classification using retinal fundus images.

The study compares a DenseNet121-based CNN with Adaptive CBAM attention and a Swin Transformer architecture under identical preprocessing, augmentation, balancing, training, and evaluation conditions.
In addition to conventional classification metrics, the project investigates predictive uncertainty, confidence behavior, reliability estimation, and explainability characteristics using Monte Carlo Dropout and perturbation-based explainability metrics.
The experiments were conducted using the APTOS 2019 Blindness Detection dataset.

---

## Authors
- **Yelizaveta Kabanova**  
  ORCID: https://orcid.org/0009-0001-2692-5066  
  Email: yelizavetakabanova@gmail.com  

---

## Research Areas

- Computer Vision
- Medical Imaging
- Deep Learning
- Vision Transformers
- Explainable AI 
- Uncertainty Estimation
- Diabetic Retinopathy Classification

---

## Scientific contributions 
- Development of an experimental framework for fair comparison of CNN and Transformer architectures under identical preprocessing, augmentation, balancing, and training conditions.
- Extension of Monte Carlo Dropout–based uncertainty estimation to the Swin Transformer architecture and comparative analysis of uncertainty behavior between convolutional and Transformer-based models.
- Demonstration that higher classification performance does not necessarily correspond to higher predictive reliability in medical image classification tasks.
- Application of the proposed Reliability Score (RS) metric for joint evaluation of predictive performance and uncertainty estimation.
- Comparative explainability analysis of CNN and Transformer attention mechanisms using perturbation-based evaluation metrics and qualitative visualizations.

---

## Key Features

- DenseNet121 + Adaptive CBAM attention
- Swin Transformer Tiny architecture
- Monte Carlo Dropout uncertainty estimation
- Reliability Score (RS) metric
- Saliency Maps and Grad-CAM explainability
- Perturbation-based explainability evaluation
- Fair comparison under identical experimental settings
- Medical image classification for diabetic retinopathy

---

## Dataset

This project uses the APTOS 2019 Blindness Detection dataset:

- 3,662 retinal fundus images
- 5 diabetic retinopathy severity classes
- Real clinical imaging conditions
- Class imbalance handling with oversampling and augmentation

Dataset link:
https://www.kaggle.com/c/aptos2019-blindness-detection

### DR Severity Classes

| Class | Label |
|---|---|
| 0 | No DR |
| 1 | Mild DR |
| 2 | Moderate DR |
| 3 | Severe DR |
| 4 | Proliferative DR |

---

## Preprocessing Pipeline

The preprocessing pipeline includes:

- Black border cropping
- Image resizing (224×224)
- Pixel normalization
- Gaussian smoothing
- Contrast enhancement
- CLAHE enhancement

These steps improve retinal structure visibility and training stability.

---

## Data Augmentation

### Oversampling Augmentation
- Horizontal flipping
- Brightness adjustment
- Rotation

### Training Augmentation
- Horizontal flipping
- Rotation
- Zoom
- Width/height shifts
- Brightness augmentation

---

# Model Architectures

## CNN Architecture

The CNN model is based on:

- DenseNet121 backbone
- Adaptive CBAM attention module
- Global Average Pooling
- Fully connected classification head
- Monte Carlo Dropout inference

### CNN Features

- Localized spatial attention
- Higher confidence calibration
- Lower predictive uncertainty
- More concentrated lesion-focused explanations

---

## Swin Transformer Architecture

The Transformer model is based on:

- Swin Transformer Tiny
- Window-based self-attention
- Shifted window mechanism
- Hierarchical representation learning
- Monte Carlo Dropout inference

### Transformer Features

- Global contextual modeling
- Long-range dependency learning
- Strong classification performance
- Distributed attention behavior

---

# Experimental Setup

| Parameter | CNN | Transformer |
|---|---|---|
| Backbone | DenseNet121 | Swin-Tiny |
| Input Size | 224×224 | 224×224 |
| Fine-tuning Strategy | Frozen backbone followed by unfreezing last 20 layers | Frozen backbone followed by full fine-tuning |
| Optimizer | Adam | Adam |
| Normalization  | Batch Normalization | Layer Normalization |
| Loss Function | Focal Loss | Focal Loss |
| Batch Size | 32 | 32 |
| Epochs | 30 | 30 |
| MC Dropout Passes | 25 | 25 |

---

# Evaluation Metrics

## Classification Metrics

- Accuracy
- F1-score
- AUC
- Quadratic Weighted Kappa (QWK)

## Uncertainty Metrics

- Predictive entropy
- Predictive variance
- Mean confidence

## Explainability Metrics

- Deletion AUC
- Insertion AUC
- Energy Concentration

## Reliability Metric

This project additionally introduces the Reliability Score (RS), an integrated metric combining:
- Classification performance (QWK)
- Predictive confidence
- Uncertainty estimation

---

# Results

## Classification Performance

| Model | QWK | Accuracy | F1 | AUC | RS |
|---|---|---|---|---|---|
| Swin Transformer | 0.938 | 0.860 | 0.860 | 0.977 | 0.578 |
| CNN DenseNet121 | 0.922 | 0.856 | 0.855 | 0.979 | 0.631 |

![Confusion Matrix CNN](figures/conf_matrix_cnn.jpg)
![Confusion Matrix Transformer](figures/conf_matrix_transformer.png)

![Correct vs Incorrect Predictions CNN](figures/corr_vs_incorr_cnn.png)
![Correct vs Incorrect Predictions CNN](figures/corr_vs_incorr_transformer.png)

---

## Key Findings

- The Swin Transformer achieved slightly better classification performance.
- The CNN demonstrated higher confidence and lower predictive uncertainty.
- Higher classification performance does not necessarily imply higher predictive reliability.
- CNN explanations were more localized around retinal lesion regions.
- Transformer explanations were more spatially distributed.

---

# Explainability Analysis

The project includes:

## CNN Explainability
- Saliency Maps

## Transformer Explainability
- Grad-CAM

## Perturbation-Based Evaluation
- Deletion AUC
- Insertion AUC
- Energy Concentration

---

# Paper

The full research paper is available in the `paper/` directory.


---

# License

This project is shared for research and educational purposes.

# Demo Code Modification Description

## Overview
The original code was developed for the BRCA dataset with 290,820 features. It has been adapted for a small-scale demo dataset of 10 samples × 100 features. All relevant modifications are listed below.

---

## 1. Model File `models/centralnet_rsnet.py`（1 modification）

### 1.1 RSNet Output Dimension
- **Original code**: `def __init__(self, block, num_block, num_classes=290820)`
- **Modified code**: `def __init__(self, block, num_block, num_classes=100)`

---

## 2. Training Script `train_RsNet.py`（3 modifications）


### 2.1 Training Epochs
- **Original code**: `epochs = 10000`
- **Modified code**: `epochs = 50`
- **Reason**: For demo purposes, lengthy training is unnecessary. 50 epochs are sufficient to demonstrate model convergence trends.


### 2.2 Early stopping patience
- **Original code**: `if epoch - best_epoch > 100`
- **Modified code**: `if epoch - best_epoch > 20`
- **Reason**: The patience threshold is scaled down to match the reduced total training epochs.


### 2.3 KFold shuffle
- **Original code**: `KFold(n_splits=5, shuffle=False)`
- **Modified code**: `KFold(n_splits=5, shuffle=True, random_state=42)`
- **Reason**: The demo dataset only contains 10 samples. Disabling shuffling causes imbalanced data distribution across folds. A fixed random state ensures reproducible results.

---

## Output Files

| File Name | Description |
|------|------|
| `multi_RSnet_Predict_PT_MAE.txt` | Tab-delimited prediction matrix with dimension 10 × 100 |
| `multi_RSNet1kf_MAE.pth` | Model weights of the optimal MAE model from the 1st fold |
| `RsNet_hyper-trim_print_out.txt` | Training log recording MSE, MAE and R2 metrics for each fold and epoch |

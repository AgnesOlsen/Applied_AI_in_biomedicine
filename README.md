# Brain Tumor Segmentation (3D UNet) & MGMT Classification

This repository contains the completed **3D UNet segmentation pipeline** (training + evaluation) for the Applied AI in Biomedicine final assignment.

## Project Structure

UNet_training_all_patients/
├── data/                         # NOT in Git — download/share via Drive
│   ├── training_images/          # Patient folders with t1, t1ce, t2, flair (.nii.gz) + mask
│   ├── seg_patient_splits.csv    # Train/val/test split definitions
│   └── valid_seg_ids.npy         # Valid patient IDs with segmentations
├── src/
│   ├── train.py                  # 3D UNet training script (MONAI, MPS/CUDA/CPU)
│   └── evaluate.py               # Evaluation curves, per-patient Dice & slice visualizations
└── results/
    ├── checkpoints/
    │   └── best_unet3d.pt        # Best trained model (share via Drive if too large for Git)
    ├── history.json              # Loss and validation Dice per epoch
    ├── val_metrics.csv           # Per-patient validation Dice scores
    └── figures/                  # training_curves.png + Ground Truth vs. Prediction plots

## How to evaluate the trained model

run: 

ROOT_DIR="/path/to/UNet_training_all_patients"

uv run --python .venv/bin/python python -u "$ROOT_DIR/src/evaluate.py" \
  --root-dir "$ROOT_DIR" \
  --num-vis 5

Outputs results/val_metrics.csv and plots in results/figures/


## Next Steps to complete in order to meet project requirements


- Implement Additional Segmentation Metrics: Add IoU, Hausdorff Distance (HD), and 95th percentile HD to evaluate.py (in addition to Dice).

- Make MGMT Methylation Classification: Build the classifier (600 labeled patients: 313 methylated / 287 unmethylated) and incorporate the unlabeled patients (e.g., via predicted masks / semi-supervised methods).

- Classification Metrics: Report Balanced Accuracy, F1 score, Sensitivity, Specificity, ROC/AUC, and Confusion Matrix.

- Explainability (XAI): Perform XAI analysis on both segmentation and classification tasks.

- Test Set Inference Script: Prepare a script to generate masks and MGMT labels in the required format (24h deadline after receiving the unlabeled test set).

- Report (6 pages, double-column): Combine methods, preprocessing, results, XAI, and appendix figures (training curves, augmentations, segmentation examples).
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# Select normalized intensity and volume features to avoid raw scanner outliers.
def select_feature_columns(columns: list[str]) -> list[str]:
    keep = [
        c for c in columns
        if c.endswith(("_norm_mean", "_norm_std"))
        or c in {"tumor_vox", "edema_vox", "core_vox", "core_to_tumor_ratio"}
    ]
    return keep


def load_dataset(
    features_csv: Path,
    labels_path: Path,
    label_col: str,
    id_col: str = "ID",
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    feat_df = pd.read_csv(features_csv)
    if labels_path.suffix.lower() in {".xlsx", ".xls"}:
        label_df = pd.read_excel(labels_path)
    else:
        label_df = pd.read_csv(labels_path)

    if id_col in label_df.columns and id_col != "patient_id":
        label_df = label_df.rename(columns={id_col: "patient_id"})

    label_df = label_df[["patient_id", label_col]].drop_duplicates("patient_id")
    merged = feat_df.merge(label_df, on="patient_id", how="inner")

    feature_cols = select_feature_columns(list(merged.columns))
    merged = merged.dropna(subset=feature_cols + [label_col]).reset_index(drop=True)


    X = merged[feature_cols].to_numpy(dtype=np.float32)
    y = merged[label_col].to_numpy(dtype=int)
    return merged, X, y

from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Quick ablation over kernel and C using out-of-fold decision scores.
def evaluate_grid(X: np.ndarray, y: np.ndarray, splits: int = 5) -> None:
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)
    for kernel in ("linear", "rbf"):
        for c_val in (0.01, 0.1, 1.0, 10.0):
            oof_scores = np.zeros(len(y), dtype=np.float64)
            oof_preds = np.zeros_like(y)
            for train_idx, val_idx in cv.split(X, y):
                base_svm = SVC(kernel=kernel, C=c_val, class_weight="balanced", random_state=42)
                model = CalibratedClassifierCV(base_svm, cv=3, ensemble=False)
                pipe = Pipeline([("scaler", StandardScaler()), ("clf", model)])
                pipe.fit(X[train_idx], y[train_idx])
                oof_scores[val_idx] = pipe.predict_proba(X[val_idx])[:, 1]
                oof_preds[val_idx] = (oof_scores[val_idx] >= 0.5).astype(int)

            auc = roc_auc_score(y, oof_scores)
            bal_acc = balanced_accuracy_score(y, oof_preds)
            print(f"kernel={kernel:6s} C={c_val:5.2f} | OOF AUC={auc:.3f} | BalAcc={bal_acc:.3f}")


# Train and evaluate a scaled RBF SVM baseline using stratified CV.
def main() -> None:
    parser = argparse.ArgumentParser(description="Train SVM baseline for MGMT classification.")
    parser.add_argument("--features-csv", type=Path, required=True)
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument("--label-col", type=str, default="mgmt_label")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--grid", action="store_true", help="Run linear/rbf C ablation grid.")
    args = parser.parse_args()

    merged, X, y = load_dataset(args.features_csv, args.labels_csv, args.label_col)

    if args.grid:
        evaluate_grid(X, y, splits=args.splits)
        return

    #args = parser.parse_args()

    

    merged, X, y = load_dataset(args.features_csv, args.labels_csv, args.label_col)
    cv = StratifiedKFold(n_splits=args.splits, shuffle=True, random_state=42)

    aucs, accs = [], []
    oof_preds = np.zeros_like(y)
    oof_probs = np.zeros(len(y), dtype=np.float64)

    for train_idx, val_idx in cv.split(X, y):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=1.0, class_weight="balanced", probability=True, random_state=42)),
        ])
        pipe.fit(X[train_idx], y[train_idx])

        probs = pipe.predict_proba(X[val_idx])[:, 1]
        preds = (probs >= 0.5).astype(int)

        oof_probs[val_idx] = probs
        oof_preds[val_idx] = preds
        aucs.append(roc_auc_score(y[val_idx], probs))
        accs.append(balanced_accuracy_score(y[val_idx], preds))

    print(f"n={len(merged)} | CV AUC: {np.mean(aucs):.3f} | CV BalAcc: {np.mean(accs):.3f}")
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y, oof_preds))

    if "mask_source" in merged.columns:
        for src, idx in merged.groupby("mask_source").groups.items():
            idx_list = list(idx)
            src_acc = balanced_accuracy_score(y[idx_list], oof_preds[idx_list])
            print(f"  mask_source={src} (n={len(idx_list)}): BalAcc={src_acc:.3f}")


if __name__ == "__main__":
    main()

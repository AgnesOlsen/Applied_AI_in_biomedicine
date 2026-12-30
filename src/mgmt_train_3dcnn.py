from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset


class MgmtCropDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: Path,
        target_size: int = 64,
        use_mask: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.target_size = target_size
        self.use_mask = use_mask

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.df.iloc[idx]
        npz_path = self.root_dir / row["crop_path"]
        with np.load(npz_path) as data:
            vol = data["mri"].astype(np.float32)  # Expected shape: (4, D, H, W)
            mask_vol = data["mask"].astype(np.float32) if self.use_mask and "mask" in data else None

        # Per-channel z-score on non-zero voxels to reduce scanner bias.
        for c in range(vol.shape[0]):
            nz = vol[c] > 0
            if np.any(nz):
                mean = vol[c, nz].mean()
                std = vol[c, nz].std() + 1e-6
                vol[c] = np.where(nz, (vol[c] - mean) / std, 0.0)

        tensor = torch.from_numpy(vol).unsqueeze(0)  # (1, 4, D, H, W)
        tensor = F.interpolate(
            tensor,
            size=(self.target_size, self.target_size, self.target_size),
            mode="trilinear",
            align_corners=False,
        ).squeeze(0)

        if self.use_mask and mask_vol is not None:
            if mask_vol.ndim == 3:
                mask_vol = mask_vol[None, ...]
            mask_tensor = torch.from_numpy(mask_vol).unsqueeze(0)  # (1, 1, D, H, W)
            mask_tensor = F.interpolate(
                mask_tensor,
                size=(self.target_size, self.target_size, self.target_size),
                mode="nearest",
            ).squeeze(0)
            mask_tensor = (mask_tensor > 0).to(torch.float32)
            tensor = torch.cat([tensor, mask_tensor], dim=0)  # (5, D, H, W)

        label = torch.tensor(float(row["MGMT value"]), dtype=torch.float32)
        patient_id = int(row["patient_id"])
        return tensor, label, patient_id


class Small3DCNN(nn.Module):
    def __init__(self, in_channels: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.SiLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.SiLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.SiLU(),
            nn.AdaptiveAvgPool3d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x)).squeeze(-1)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a compact 3D CNN for MGMT classification.")
    parser.add_argument("--index-csv", type=Path, required=True, help="CSV with patient_id, crop_path, MGMT value")
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for checkpoints and OOF outputs")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--use-mask", action="store_true", help="Append segmentation mask as a 5th input channel")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    in_channels = 5 if args.use_mask else 4

    df = pd.read_csv(args.index_csv).dropna(subset=["patient_id", "crop_path", "MGMT value"]).copy()
    df["MGMT value"] = df["MGMT value"].astype(int)

    device = get_device()
    splitter = StratifiedGroupKFold(n_splits=args.splits)
    groups = df["patient_id"].to_numpy()
    y = df["MGMT value"].to_numpy()

    fold_aucs: list[float] = []
    fold_summaries: list[dict[str, float | int | str]] = []
    oof_rows: list[dict[str, float | int | str]] = []

    for fold, (train_idx, val_idx) in enumerate(splitter.split(df, y, groups), start=1):
        val_df = df.iloc[val_idx].reset_index(drop=True)
        train_ds = MgmtCropDataset(df.iloc[train_idx], args.root_dir, target_size=args.size, use_mask=args.use_mask)
        val_ds = MgmtCropDataset(val_df, args.root_dir, target_size=args.size, use_mask=args.use_mask)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

        model = Small3DCNN(in_channels=in_channels).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        criterion = nn.BCEWithLogitsLoss()

        best_auc = -1.0
        best_bal_acc = 0.0
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        best_probs: list[float] = []
        best_trues: list[float] = []

        for epoch in range(1, args.epochs + 1):
            model.train()
            for x, targets, _ in train_loader:
                x, targets = x.to(device), targets.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()

            model.eval()
            probs, trues = [], []
            with torch.no_grad():
                for x, targets, _ in val_loader:
                    logits = model(x.to(device))
                    probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                    trues.extend(targets.numpy().tolist())

            auc = float(roc_auc_score(trues, probs))
            preds = [int(p >= 0.5) for p in probs]
            bal_acc = float(balanced_accuracy_score(trues, preds))

            # Save the best checkpoint per fold based on validation AUC.
            if auc > best_auc:
                best_auc = auc
                best_bal_acc = bal_acc
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_probs = probs
                best_trues = trues

            print(f"fold={fold} epoch={epoch:02d} | val AUC={auc:.3f} | BalAcc={bal_acc:.3f}")

        suffix = "_mask" if args.use_mask else ""
        ckpt_path = args.output_dir / f"mgmt_3dcnn{suffix}_fold{fold}.pt"
        if best_state is not None:
            torch.save(best_state, ckpt_path)

        fold_aucs.append(best_auc)
        fold_summaries.append(
            {
                "fold": fold,
                "best_epoch": best_epoch,
                "best_val_auc": best_auc,
                "best_val_bal_acc": best_bal_acc,
                "checkpoint": str(ckpt_path),
            }
        )

        # Store out-of-fold predictions from the best epoch for notebook evaluation.
        for pid, yt, yp in zip(val_df["patient_id"].tolist(), best_trues, best_probs):
            row_dict: dict[str, float | int | str] = {
                "fold": fold,
                "patient_id": int(pid),
                "y_true": int(yt),
                "y_prob": float(yp),
            }
            if "mask_source" in val_df.columns:
                mask_val = val_df.loc[val_df["patient_id"] == pid, "mask_source"].iloc[0]
                row_dict["mask_source"] = str(mask_val)
            oof_rows.append(row_dict)

    suffix = "_mask" if args.use_mask else ""
    oof_path = args.output_dir / f"mgmt_3dcnn{suffix}_oof.csv"
    oof_df = pd.DataFrame(oof_rows)
    oof_df.to_csv(oof_path, index=False)

    oof_auc = float(roc_auc_score(oof_df["y_true"], oof_df["y_prob"]))
    oof_bal_acc = float(balanced_accuracy_score(oof_df["y_true"], (oof_df["y_prob"] >= 0.5).astype(int)))

    metrics_path = args.output_dir / f"mgmt_3dcnn{suffix}_metrics.json"
    summary = {
        "in_channels": in_channels,
        "use_mask": args.use_mask,
        "mean_best_fold_auc": float(np.mean(fold_aucs)),
        "oof_auc": oof_auc,
        "oof_bal_acc": oof_bal_acc,
        "folds": fold_summaries,
        "oof_csv": str(oof_path),
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Mean best fold AUC: {np.mean(fold_aucs):.3f} | OOF AUC: {oof_auc:.3f} | OOF BalAcc: {oof_bal_acc:.3f}")
    print(f"Saved OOF predictions to {oof_path}")


if __name__ == "__main__":
    main()

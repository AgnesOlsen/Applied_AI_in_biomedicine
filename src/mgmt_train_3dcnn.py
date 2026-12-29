from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F


class MgmtCropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root_dir: Path, target_size: int = 64) -> None:
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.target_size = target_size

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.df.iloc[idx]
        npz_path = self.root_dir / row["crop_path"]
        with np.load(npz_path) as data:
            vol = data["mri"].astype(np.float32)  # Expected shape: (4, D, H, W)

        # Per-channel z-score on non-zero voxels to reduce scanner bias.
        for c in range(vol.shape[0]):
            mask = vol[c] > 0
            if np.any(mask):
                mean = vol[c, mask].mean()
                std = vol[c, mask].std() + 1e-6
                vol[c] = np.where(mask, (vol[c] - mean) / std, 0.0)

        tensor = torch.from_numpy(vol).unsqueeze(0)  # (1, 4, D, H, W) -> squeeze later
        tensor = F.interpolate(
            tensor,
            size=(self.target_size, self.target_size, self.target_size),
            mode="trilinear",
            align_corners=False,
        ).squeeze(0)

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
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--splits", type=int, default=5)
    args = parser.parse_args()

    df = pd.read_csv(args.index_csv).dropna(subset=["patient_id", "crop_path", "MGMT value"]).copy()
    df["MGMT value"] = df["MGMT value"].astype(int)

    device = get_device()
    splitter = StratifiedGroupKFold(n_splits=args.splits)
    groups = df["patient_id"].to_numpy()
    y = df["MGMT value"].to_numpy()

    fold_aucs: list[float] = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(df, y, groups), start=1):
        train_ds = MgmtCropDataset(df.iloc[train_idx], args.root_dir, target_size=args.size)
        val_ds = MgmtCropDataset(df.iloc[val_idx], args.root_dir, target_size=args.size)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

        model = Small3DCNN(in_channels=4).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        criterion = nn.BCEWithLogitsLoss()

        best_auc = 0.5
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

            auc = roc_auc_score(trues, probs)
            preds = [int(p >= 0.5) for p in probs]
            bal_acc = balanced_accuracy_score(trues, preds)
            best_auc = max(best_auc, auc)
            print(f"fold={fold} epoch={epoch:02d} | val AUC={auc:.3f} | BalAcc={bal_acc:.3f}")

        fold_aucs.append(best_auc)

    print(f"Mean best fold AUC: {np.mean(fold_aucs):.3f}")


if __name__ == "__main__":
    main()

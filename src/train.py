import argparse
import glob
import json
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from monai.networks.nets import UNet
from torch.utils.data import DataLoader, Dataset


class BrainTumorPatchDataset(Dataset):
    """3D patch dataset for multi-modal BraTS MRI volumes."""

    def __init__(self, df: pd.DataFrame, patch_size=(96, 96, 96), is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.patch_size = patch_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.df)

    def _load_norm(self, path: str) -> np.ndarray:
        arr = nib.load(path).get_fdata().astype(np.float32)
        fg = arr > 0
        if fg.any():
            arr = (arr - arr[fg].mean()) / (arr[fg].std() + 1e-8)
        return arr

    def _random_or_center_crop(self, img_4d: np.ndarray, mask_3d: np.ndarray):
        _, d, h, w = img_4d.shape
        pd_size, ph_size, pw_size = self.patch_size

        pad_d = max(0, pd_size - d)
        pad_h = max(0, ph_size - h)
        pad_w = max(0, pw_size - w)
        if pad_d or pad_h or pad_w:
            img_4d = np.pad(img_4d, ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)), mode="constant")
            mask_3d = np.pad(mask_3d, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant")
            _, d, h, w = img_4d.shape

        if self.is_train:
            d0 = np.random.randint(0, d - pd_size + 1)
            h0 = np.random.randint(0, h - ph_size + 1)
            w0 = np.random.randint(0, w - pw_size + 1)
        else:
            d0 = (d - pd_size) // 2
            h0 = (h - ph_size) // 2
            w0 = (w - pw_size) // 2

        return (
            img_4d[:, d0 : d0 + pd_size, h0 : h0 + ph_size, w0 : w0 + pw_size],
            mask_3d[d0 : d0 + pd_size, h0 : h0 + ph_size, w0 : w0 + pw_size],
        )

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_4d = np.stack(
            [
                self._load_norm(row["t1"]),
                self._load_norm(row["t1ce"]),
                self._load_norm(row["t2"]),
                self._load_norm(row["flair"]),
            ],
            axis=0,
        )
        mask_3d = nib.load(row["mask"]).get_fdata().astype(np.int64)
        mask_3d[mask_3d == 4] = 3
        img_crop, mask_crop = self._random_or_center_crop(img_4d, mask_3d)
        return torch.from_numpy(img_crop), torch.from_numpy(mask_crop)


class SoftDiceLoss(nn.Module):
    """Multi-class soft Dice loss."""

    def __init__(self, num_classes: int = 4, smooth: float = 1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        targets_oh = nn.functional.one_hot(targets.long(), num_classes=self.num_classes)
        targets_oh = targets_oh.permute(0, 4, 1, 2, 3).float()

        dims = (0, 2, 3, 4)
        intersection = torch.sum(probs * targets_oh, dim=dims)
        cardinality = torch.sum(probs + targets_oh, dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - torch.mean(dice_per_class)


def compute_dice_per_class(logits: torch.Tensor, targets: torch.Tensor, num_classes: int = 4, smooth: float = 1e-5):
    preds = torch.argmax(logits, dim=1)
    preds_oh = nn.functional.one_hot(preds, num_classes=num_classes).permute(0, 4, 1, 2, 3).float()
    targets_oh = nn.functional.one_hot(targets.long(), num_classes=num_classes).permute(0, 4, 1, 2, 3).float()

    dims = (0, 2, 3, 4)
    intersection = torch.sum(preds_oh * targets_oh, dim=dims)
    cardinality = torch.sum(preds_oh + targets_oh, dim=dims)
    return ((2.0 * intersection + smooth) / (cardinality + smooth)).detach().cpu().numpy()


def build_patient_df(images_root: Path, splits_csv: Path, valid_ids_path: Path) -> pd.DataFrame:
    splits_df = pd.read_csv(splits_csv)
    splits_df["ID_str"] = splits_df["ID"].astype(str).str.strip()
    splits_df["split"] = splits_df["split"].astype(str).str.strip()

    valid_ids = set(np.load(valid_ids_path, allow_pickle=True).astype(str))
    filtered = splits_df[splits_df["ID_str"].isin(valid_ids)].drop_duplicates(subset=["ID_str"])

    rows = []
    for _, r in filtered.iterrows():
        pid = r["ID_str"]
        pdir = images_root / pid
        t1, t1ce, t2, flair = [pdir / f"{m}.nii.gz" for m in ["t1", "t1ce", "t2", "flair"]]
        segs = sorted(glob.glob(str(pdir / "*seg*.nii*")) + glob.glob(str(pdir / "*mask*.nii*")))
        if all(p.is_file() and p.stat().st_size > 0 for p in [t1, t1ce, t2, flair]) and segs:
            rows.append(
                {
                    "patient_id": pid,
                    "split": r["split"],
                    "t1": str(t1),
                    "t1ce": str(t1ce),
                    "t2": str(t2),
                    "flair": str(flair),
                    "mask": segs[0],
                }
            )
    return pd.DataFrame(rows)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def main():
    parser = argparse.ArgumentParser(description="Train 3D BraTS UNet using data/ and results/ layout.")
    parser.add_argument("--root-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    data_dir = args.root_dir / "data"
    images_root = data_dir / "training_images"
    splits_csv = data_dir / "seg_patient_splits.csv"
    valid_ids_path = data_dir / "valid_seg_ids.npy"

    ckpt_dir = args.root_dir / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (args.root_dir / "results" / "figures").mkdir(parents=True, exist_ok=True)

    df = build_patient_df(images_root, splits_csv, valid_ids_path)
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    print(f"Dataset ready -> total: {len(df)} | train: {len(train_df)} | val: {len(val_df)}", flush=True)

    train_loader = DataLoader(
        BrainTumorPatchDataset(train_df, patch_size=(96, 96, 96), is_train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        BrainTumorPatchDataset(val_df, patch_size=(96, 96, 96), is_train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = resolve_device(args.device)
    print(f"Using device: {device}", flush=True)

    model = UNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=4,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
    ).to(device)

    ce_loss = nn.CrossEntropyLoss()
    dice_loss = SoftDiceLoss(num_classes=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 1
    best_val_dice = -1.0
    history = []

    if args.resume and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_val_dice = float(ckpt.get("best_val_dice", -1.0))
            history = ckpt.get("history", [])
            print(f"Resumed checkpoint from epoch {ckpt['epoch']} (best Dice: {best_val_dice:.4f})", flush=True)
        else:
            model.load_state_dict(ckpt)
            print(f"Loaded weights-only checkpoint from {args.resume}", flush=True)

    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"
    best_ckpt_path = ckpt_dir / "best_unet3d.pt"
    history_path = args.root_dir / "results" / "history.json"

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = 0.5 * ce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item()

        scheduler.step()
        avg_train_loss = train_loss_sum / max(len(train_loader), 1)

        model.eval()
        val_loss_sum = 0.0
        val_dice_sum = np.zeros(4, dtype=np.float64)
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                logits = model(images)
                loss = 0.5 * ce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)
                val_loss_sum += loss.item()
                val_dice_sum += compute_dice_per_class(logits, masks, num_classes=4)

        avg_val_loss = val_loss_sum / max(len(val_loader), 1)
        class_dice = val_dice_sum / max(len(val_loader), 1)
        mean_tumor_dice = float(class_dice[1:].mean())

        record = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "dice_1_2_3": class_dice[1:].round(4).tolist(),
            "mean_tumor_dice": mean_tumor_dice,
        }
        history.append(record)
        print(
            f"Epoch [{epoch:03d}/{args.epochs:03d}] | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Tumor Dice (1,2,3): {class_dice[1:].round(3)} | Mean Tumor Dice: {mean_tumor_dice:.4f}",
            flush=True,
        )

        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_dice": max(best_val_dice, mean_tumor_dice),
            "history": history,
        }
        torch.save(payload, last_ckpt_path)
        history_path.write_text(json.dumps(history, indent=2))

        if mean_tumor_dice > best_val_dice:
            best_val_dice = mean_tumor_dice
            torch.save(model.state_dict(), best_ckpt_path)


if __name__ == "__main__":
    main()

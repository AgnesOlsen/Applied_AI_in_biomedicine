import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import UNet


def load_norm(path: str) -> np.ndarray:
    arr = nib.load(path).get_fdata().astype(np.float32)
    fg = arr > 0
    if fg.any():
        arr = (arr - arr[fg].mean()) / (arr[fg].std() + 1e-8)
    return arr


def dice_binary(pred: np.ndarray, target: np.ndarray, eps: float = 1e-6) -> float:
    inter = np.logical_and(pred, target).sum()
    denom = pred.sum() + target.sum()
    if denom == 0:
        return float("nan")
    return float((2.0 * inter + eps) / (denom + eps))


def build_val_df(data_dir: Path) -> pd.DataFrame:
    splits_df = pd.read_csv(data_dir / "seg_patient_splits.csv")
    splits_df["ID_str"] = splits_df["ID"].astype(str).str.strip()
    splits_df["split"] = splits_df["split"].astype(str).str.strip()

    valid_ids = set(np.load(data_dir / "valid_seg_ids.npy", allow_pickle=True).astype(str))
    val_ids = splits_df[
        splits_df["ID_str"].isin(valid_ids) & (splits_df["split"] == "val")
    ]["ID_str"].unique()

    rows = []
    for pid in val_ids:
        pdir = data_dir / "training_images" / pid
        mods = [pdir / f"{m}.nii.gz" for m in ["t1", "t1ce", "t2", "flair"]]
        segs = sorted(glob.glob(str(pdir / "*seg*.nii*")) + glob.glob(str(pdir / "*mask*.nii*")))
        if all(p.is_file() and p.stat().st_size > 0 for p in mods) and segs:
            rows.append(
                {
                    "patient_id": pid,
                    "t1": str(mods[0]),
                    "t1ce": str(mods[1]),
                    "t2": str(mods[2]),
                    "flair": str(mods[3]),
                    "mask": segs[0],
                }
            )
    return pd.DataFrame(rows)


def plot_curves(history_path: Path, out_path: Path) -> None:
    if not history_path.is_file():
        return
    history = json.loads(history_path.read_text())
    epochs = [h["epoch"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, [h["train_loss"] for h in history], label="Train")
    ax1.plot(epochs, [h["val_loss"] for h in history], label="Val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    class_colors = ["#e63946", "#2a9d8f", "#f4a261"]
    dice_arr = np.array([h["dice_1_2_3"] for h in history])
    for c, (name, color) in enumerate(zip(["Class 1", "Class 2", "Class 3"], class_colors)):
        ax2.plot(epochs, dice_arr[:, c], label=name, color=color)
    ax2.plot(epochs, [h["mean_tumor_dice"] for h in history], "--", color="#111111", label="Mean Tumor")
    ax2.set_title("Validation Dice")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 3D BraTS UNet checkpoints.")
    parser.add_argument("--root-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--num-vis", type=int, default=3)
    parser.add_argument("--max-patients", type=int, default=None)
    parser.add_argument("--overlap", type=float, default=0.5)
    args = parser.parse_args()

    data_dir = args.root_dir / "data"
    results_dir = args.root_dir / "results"
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_curves(results_dir / "history.json", fig_dir / "training_curves.png")

    ckpt_path = args.checkpoint or (results_dir / "checkpoints" / "best_unet3d.pt")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    model = UNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=4,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    val_df = build_val_df(data_dir)
    if args.max_patients:
        val_df = val_df.iloc[: args.max_patients].reset_index(drop=True)

    seg_cmap = ListedColormap(["none", "#e63946", "#2a9d8f", "#f4a261"])
    metrics = []

    for i, row in val_df.iterrows():
        img_4d = np.stack([load_norm(row[m]) for m in ["t1", "t1ce", "t2", "flair"]], axis=0)
        gt = nib.load(row["mask"]).get_fdata().astype(np.int64)
        gt[gt == 4] = 3

        x = torch.from_numpy(img_4d).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = sliding_window_inference(
                x,
                roi_size=(96, 96, 96),
                sw_batch_size=2,
                predictor=model,
                overlap=args.overlap,
            )
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

        d1 = dice_binary(pred == 1, gt == 1)
        d2 = dice_binary(pred == 2, gt == 2)
        d3 = dice_binary(pred == 3, gt == 3)
        d_mean = float(np.nanmean([d1, d2, d3]))

        metrics.append(
            {
                "patient_id": row["patient_id"],
                "dice_c1": d1,
                "dice_c2": d2,
                "dice_c3": d3,
                "dice_mean": d_mean,
            }
        )

        if i < args.num_vis:
            zs = np.where((gt > 0).sum(axis=(0, 1)) > 0)[0]
            z = int(zs[len(zs) // 2]) if len(zs) else gt.shape[2] // 2

            fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
            axes[0].imshow(img_4d[1, :, :, z].T, cmap="gray", origin="lower")
            axes[0].set_title(f"{row['patient_id']} T1ce (z={z})")

            axes[1].imshow(img_4d[1, :, :, z].T, cmap="gray", origin="lower")
            axes[1].imshow(
                np.ma.masked_where(gt[:, :, z] == 0, gt[:, :, z]).T,
                cmap=seg_cmap,
                vmin=0,
                vmax=3,
                origin="lower",
            )
            axes[1].set_title("Ground Truth")

            axes[2].imshow(img_4d[1, :, :, z].T, cmap="gray", origin="lower")
            axes[2].imshow(
                np.ma.masked_where(pred[:, :, z] == 0, pred[:, :, z]).T,
                cmap=seg_cmap,
                vmin=0,
                vmax=3,
                origin="lower",
            )
            axes[2].set_title(f"Pred (mean={d_mean:.3f})")

            for ax in axes:
                ax.axis("off")
            plt.tight_layout()
            plt.savefig(fig_dir / f"val_{row['patient_id']}_z{z}.png", dpi=150)
            plt.close(fig)

    mdf = pd.DataFrame(metrics)
    mdf.to_csv(results_dir / "val_metrics.csv", index=False)
    print(mdf[["dice_c1", "dice_c2", "dice_c3", "dice_mean"]].mean().round(4))


if __name__ == "__main__":
    main()

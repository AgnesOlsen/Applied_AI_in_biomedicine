from __future__ import annotations

import argparse
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import UNet

MODALITIES = ("t1", "t1ce", "t2", "flair")

# Crop 3D tumor ROIs around segmentation masks to shrink volumes and focus on the lesion.

# Load a NIfTI volume as float32.
def load_nifti(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)

# Compute a padded 3D bounding box around non-zero mask voxels.
def compute_bbox(mask: np.ndarray, pad: int = 8) -> tuple[slice, slice, slice] | None:
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return None
    mins = np.maximum(coords.min(axis=0) - pad, 0)
    maxs = np.minimum(coords.max(axis=0) + pad + 1, mask.shape)
    return tuple(slice(int(lo), int(hi)) for lo, hi in zip(mins, maxs))

# Foreground z-score normalization per channel; raw NIfTI files are not pre-normalized on disk.
def normalize_channels(vols: np.ndarray) -> np.ndarray:
    out = np.empty_like(vols, dtype=np.float32)
    for c in range(vols.shape[0]):
        ch = vols[c]
        fg = ch > 0
        if np.any(fg):
            out[c] = (ch - ch[fg].mean()) / (ch[fg].std() + 1e-8)
        else:
            out[c] = ch
    return out

# Rebuild the UNet architecture and load weights from best_unet3d.pt (checkpoints only store weights).
def build_unet(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    model = UNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=4,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
    ).to(device)
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model

# Run sliding-window inference here instead of evaluate.py, which is tailored to validation metrics.
@torch.no_grad()
def predict_mask(model: torch.nn.Module, vols: np.ndarray, device: torch.device) -> np.ndarray:
    normed = normalize_channels(vols)
    tensor = torch.from_numpy(normed).unsqueeze(0).to(device)
    logits = sliding_window_inference(
        inputs=tensor,
        roi_size=(96, 96, 96),
        sw_batch_size=1,
        predictor=model,
        overlap=0.25,
    )
    pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.int16)
    pred[pred == 4] = 3
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop tumor ROIs into data/rois.")
    parser.add_argument("--root-dir", type=Path, required=True)
    parser.add_argument("--pad", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    images_dir = args.root_dir / "data" / "training_images"
    out_dir = args.root_dir / "data" / "rois"
    pred_mask_dir = args.root_dir / "results" / "pred_masks"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = args.checkpoint or (args.root_dir / "results" / "checkpoints" / "best_unet3d.pt")
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model: torch.nn.Module | None = None

    records: list[dict[str, object]] = []

    patient_dirs = sorted(
        images_dir.iterdir(),
        key=lambda p: (not p.name.isdigit(), int(p.name) if p.name.isdigit() else p.name),
    )

    for patient_dir in patient_dirs:
        if not patient_dir.is_dir():
            continue

        patient_id = patient_dir.name
        print(f"[{patient_id}] processing...", flush=True)
        mod_paths = {m: patient_dir / f"{m}.nii.gz" for m in MODALITIES}
        if not all(p.exists() for p in mod_paths.values()):
            records.append({"patient_id": patient_id, "status": "missing_modality", "mask_source": "none"})
            continue

        vols = np.stack([load_nifti(mod_paths[m]) for m in MODALITIES], axis=0)
        gt_mask_path = patient_dir / "seg.nii.gz"

        if gt_mask_path.exists():
            mask = load_nifti(gt_mask_path).astype(np.int16)
            mask[mask == 4] = 3
            mask_source = "gt"
        else:
            print(f"[INFO] Patient {patient_id}: no ground-truth mask, running UNet inference...", flush=True)
            if not ckpt_path.exists():
                records.append({"patient_id": patient_id, "status": "missing_mask_and_ckpt", "mask_source": "none"})
                continue

            if model is None:
                model = build_unet(ckpt_path, device)

            mask = predict_mask(model, vols, device)
            pred_mask_dir.mkdir(parents=True, exist_ok=True)
            ref_img = nib.load(str(mod_paths["flair"]))
            nib.save(
                nib.Nifti1Image(mask, ref_img.affine),
                str(pred_mask_dir / f"{patient_id}_pred_seg.nii.gz"),
            )
            mask_source = "pred"

        bbox = compute_bbox(mask, pad=args.pad)
        if bbox is None:
            records.append({"patient_id": patient_id, "status": "empty_mask", "mask_source": mask_source})
            continue

        roi_mri = vols[:, bbox[0], bbox[1], bbox[2]]
        roi_mask = mask[bbox]
        roi_path = out_dir / f"{patient_id}_roi.npz"
        np.savez_compressed(roi_path, mri=roi_mri, mask=roi_mask, mask_source=mask_source)

        records.append({
            "patient_id": patient_id,
            "status": "ok",
            "mask_source": mask_source,
            "roi_path": str(roi_path.relative_to(args.root_dir)),
            "shape": "x".join(map(str, roi_mask.shape)),
        })

    manifest_path = out_dir / "crop_manifest.csv"
    pd.DataFrame(records).to_csv(manifest_path, index=False)
    print(f"Wrote {len(records)} rows to {manifest_path}")


if __name__ == "__main__":
    main()

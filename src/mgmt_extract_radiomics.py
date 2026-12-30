from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# Extract simple volume, ratio, and intensity summary features for each cropped ROI.
# Extract raw and per-patient z-scored intensity summaries inside the tumor ROI.
def extract_basic_features(patient_id: str, mask_source: str, mri: np.ndarray, mask: np.ndarray) -> dict[str, object]:
    tumor_vox = mask > 0
    total_vol = int(tumor_vox.sum())

    row: dict[str, object] = {
        "patient_id": patient_id,
        "mask_source": mask_source,
        "tumor_vox": total_vol,
        "edema_vox": int((mask == 2).sum()),
        "core_vox": int((mask == 3).sum()),
    }
    row["core_to_tumor_ratio"] = float(row["core_vox"]) / total_vol if total_vol > 0 else 0.0

    mod_names = ("t1", "t1ce", "t2", "flair")
    for idx, name in enumerate(mod_names):
        vol = mri[idx].astype(np.float32)
        bg = vol[vol > 0]
        if bg.size > 0:
            vol_norm = (vol - bg.mean()) / (bg.std() + 1e-8)
        else:
            vol_norm = vol

        vals = vol[tumor_vox]
        vals_norm = vol_norm[tumor_vox]
        if vals.size > 0:
            row[f"{name}_mean"] = float(vals.mean())
            row[f"{name}_std"] = float(vals.std())
            row[f"{name}_p90"] = float(np.percentile(vals, 90))
            row[f"{name}_norm_mean"] = float(vals_norm.mean())
            row[f"{name}_norm_std"] = float(vals_norm.std())
        else:
            for col in ("mean", "std", "p90", "norm_mean", "norm_std"):
                row[f"{name}_{col}"] = np.nan

    return row



# Read crop_manifest.csv, loop over valid ROIs, and write the baseline feature table.
def main() -> None:
    parser = argparse.ArgumentParser(description="Extract baseline ROI features from crop_manifest.csv.")
    parser.add_argument("--root-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest_path = args.root_dir / "data" / "rois" / "crop_manifest.csv"
    df = pd.read_csv(manifest_path)
    ok_df = df[df["status"] == "ok"].copy()

    rows: list[dict[str, object]] = []
    for _, rec in ok_df.iterrows():
        roi = np.load(args.root_dir / rec["roi_path"])
        rows.append(
            extract_basic_features(
                patient_id=str(rec["patient_id"]),
                mask_source=str(rec["mask_source"]),
                mri=roi["mri"],
                mask=roi["mask"],
            )
        )

    out_path = args.root_dir / "results" / "mgmt_features_baseline.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Saved {len(rows)} feature rows to {out_path}", flush=True)


if __name__ == "__main__":
    main()

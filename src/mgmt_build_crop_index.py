from __future__ import annotations

import argparse
from pathlib import Path
import re
import pandas as pd


# Extract numeric patient ID from filenames like patient_001_crop.npz or 1.nii.gz.
def extract_patient_id(path: Path) -> int | None:
    match = re.search(r"(\d+)", path.stem.split(".")[0])
    return int(match.group(1)) if match else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MGMT crop index CSV.")
    parser.add_argument("--crops-dir", type=Path, required=True)
    parser.add_argument("--labels-xlsx", type=Path, default=Path("data/training_metadata.xlsx"))
    parser.add_argument("--pattern", type=str, default="*.npz")
    parser.add_argument("--out-csv", type=Path, default=Path("results/mgmt_crop_index.csv"))
    args = parser.parse_args()

    labels_df = pd.read_excel(args.labels_xlsx)[["ID", "MGMT value"]].dropna(subset=["MGMT value"])
    labels_df["patient_id"] = labels_df["ID"].astype(int)
    label_map = dict(zip(labels_df["patient_id"], labels_df["MGMT value"].astype(int)))

    rows = []
    for file_path in sorted(args.crops_dir.rglob(args.pattern)):
        pid = extract_patient_id(file_path)
        if pid is not None and pid in label_map:
            rows.append({
                "patient_id": pid,
                "crop_path": file_path.as_posix(),
                "MGMT value": label_map[pid],
            })

    out_df = pd.DataFrame(rows).drop_duplicates(subset=["patient_id", "crop_path"])
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"Saved {len(out_df)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()

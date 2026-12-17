# cleanup_labels.py
import shutil
from pathlib import Path
import pandas as pd


def apply_quarantine_cleanup(data_root="Tiles", quarantine_dir="quarantine_train"):
    q_root = Path(quarantine_dir)
    manifest = pd.read_csv(q_root / "manifest.csv", dtype=str)

    keep_dir = q_root / "keep"
    kept_by_name = {p.name: p for p in keep_dir.rglob("*") if p.is_file()} if keep_dir.exists() else {}

    files_to_drop = set()
    restored = 0

    for _, row in manifest.iterrows():
        orig_path = Path(row["orig_file"])
        q_path = Path(row["quarantine_file"])

        if q_path.name in kept_by_name:
            orig_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(kept_by_name[q_path.name]), str(orig_path))
            restored += 1
        else:
            files_to_drop.add(row["orig_file"])

    removed_rows = 0
    for csv_path in sorted(Path(data_root).glob("*/labels.csv")):
        df = pd.read_csv(csv_path, dtype=str)
        full_paths = str(csv_path.parent) + "/" + df["file"]
        drop_mask = full_paths.isin(files_to_drop)

        if drop_mask.any():
            removed_rows += int(drop_mask.sum())
            df[~drop_mask].to_csv(csv_path, index=False)

    print(f"Cleanup complete | Restored valid tiles: {restored} | Removed rows from labels.csv: {removed_rows}")


if __name__ == "__main__":
    apply_quarantine_cleanup(data_root="Tiles", quarantine_dir="quarantine_train")

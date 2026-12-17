import csv
import shutil
from pathlib import Path

TILES = Path("Tiles")          # holds german/, lpchars/, indonesian/ ... each with its labels.csv

for csv_path in sorted(TILES.glob("*/labels.csv")):
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    kept = [r for r in rows if (csv_path.parent / r["file"]).exists()]
    removed = len(rows) - len(kept)

    if removed:
        shutil.copy(csv_path, csv_path.with_name("labels_backup.csv"))   # keep the old one, just in case
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept)

    print(f"{csv_path.parent.name:<12} {len(rows):>6} rows -> {len(kept):>6} kept, {removed} removed")

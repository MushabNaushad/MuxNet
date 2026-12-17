import shutil
from pathlib import Path
import cv2
import pandas as pd

CLASSES = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
BASE_DIR = Path(__file__).resolve().parent  # Always resolves to MODEL/


def _index_files(folder: Path) -> dict[str, Path]:
    if not folder.exists():
        return {}
    return {p.name: p for p in folder.rglob("*") if p.is_file()}


def apply_manifest():
    data_path = BASE_DIR / "Tiles"
    q_root = BASE_DIR / "quarantine_train"
    m_path = q_root / "manifest.csv"

    if not m_path.exists():
        raise FileNotFoundError(f"Could not find manifest at: {m_path}")

    df = pd.read_csv(m_path, dtype=str)
    if "action" not in df.columns:
        raise ValueError("Missing 'action' column in manifest.csv.")

    # Validate all actions before moving or modifying anything
    for idx, act in df["action"].fillna("").str.strip().items():
        if act.lower() not in {"keep", "junk", "invert"} and act.upper() not in CLASSES:
            raise ValueError(f"Row {idx}: invalid action '{act}' for {df.at[idx, 'orig_file']}")

    # Index extra folders in case any tiles were manually dragged into keep/ or invert/
    keep_index = _index_files(q_root / "keep")
    invert_index = _index_files(BASE_DIR / "invert")

    def locate_image(q_path: Path, orig_path: Path) -> Path | None:
        for candidate in (
            q_path,
            keep_index.get(q_path.name),
            keep_index.get(orig_path.name),
            invert_index.get(q_path.name),
            invert_index.get(orig_path.name),
            orig_path,
        ):
            if candidate is not None and candidate.exists():
                return candidate
        return None

    files_to_drop = set()
    label_updates = {}
    counts = {"keep": 0, "junk": 0, "invert": 0, "relabel": 0, "missing": 0}

    for _, row in df.iterrows():
        act = str(row["action"]).strip()
        act_lower = act.lower()

        orig_rel = Path(row["orig_file"]).as_posix()   # e.g. "Tiles/indonesian/L/train211_1_4.png"
        orig_path = BASE_DIR / orig_rel
        q_path = BASE_DIR / Path(row["quarantine_file"])
        found_img = locate_image(q_path, orig_path)

        if act_lower == "junk":
            files_to_drop.add(orig_rel)
            if found_img is not None and found_img.exists():
                found_img.unlink()
            counts["junk"] += 1

        elif act_lower == "keep":
            if found_img is None:
                print(f"Warning: missing file for keep -> {q_path}")
                counts["missing"] += 1
                continue
            if found_img.resolve() != orig_path.resolve():
                orig_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(found_img), str(orig_path))
            counts["keep"] += 1

        elif act_lower == "invert":
            if found_img is None:
                print(f"Warning: missing file for invert -> {q_path}")
                counts["missing"] += 1
                continue
            gray = cv2.imread(str(found_img), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise IOError(f"Could not read image for inversion: {found_img}")

            orig_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(orig_path), 255 - gray)
            if found_img.resolve() != orig_path.resolve() and found_img.exists():
                found_img.unlink()
            counts["invert"] += 1

        else:
            # Single character relabel (0-9 / A-Z)
            if found_img is None:
                print(f"Warning: missing file for relabel '{act.upper()}' -> {q_path}")
                counts["missing"] += 1
                continue
            if found_img.resolve() != orig_path.resolve():
                orig_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(found_img), str(orig_path))
            label_updates[orig_rel] = act.upper()
            counts["relabel"] += 1

    # Sync changes to Tiles/german/labels.csv, Tiles/indonesian/labels.csv, Tiles/lpchars/labels.csv
    for csv_path in sorted(data_path.glob("*/labels.csv")):
        lbl_df = pd.read_csv(csv_path, dtype=str)
        source_prefix = csv_path.parent.relative_to(BASE_DIR).as_posix()
        rel_paths = [f"{source_prefix}/{f}" for f in lbl_df["file"]]

        updated_here = 0
        for i, rp in enumerate(rel_paths):
            if rp in label_updates:
                lbl_df.at[lbl_df.index[i], "label"] = label_updates[rp]
                updated_here += 1

        drop_mask = pd.Series(rel_paths, index=lbl_df.index).isin(files_to_drop)
        removed_here = int(drop_mask.sum())
        if removed_here > 0:
            lbl_df = lbl_df[~drop_mask]

        lbl_df.to_csv(csv_path, index=False)
        print(f"Synced {source_prefix}/labels.csv -> updated: {updated_here}, removed: {removed_here}")

    print("\nDone:")
    print(f"  Kept as-is      : {counts['keep']}")
    print(f"  Inverted & kept : {counts['invert']}")
    print(f"  Relabeled       : {counts['relabel']}")
    print(f"  Junk deleted    : {counts['junk']}")
    if counts["missing"]:
        print(f"  Missing files   : {counts['missing']}")


if __name__ == "__main__":
    apply_manifest()
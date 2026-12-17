import csv
from pathlib import Path

DATA_DIR  = Path("Data")          # holds one folder per source, each with its own labels.csv
WEAK      = 50                    # fewer training tiles than this = weak class
CLASSES   = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# ---- read every source's labels.csv ------------------------------------------------
rows = []
for csv_path in sorted(DATA_DIR.glob("*/labels.csv")):
    with open(csv_path) as f:
        rows += list(csv.DictReader(f))
sources = sorted({r["source"] for r in rows})
splits  = sorted({r["split"] for r in rows})
print(f"{len(rows)} tiles from sources: {', '.join(sources)}\n")

# ---- count per class, per split, per source ------------------------------------------
def count(rows, **match):
    c = {ch: 0 for ch in CLASSES}
    for r in rows:
        if all(r[k] == v for k, v in match.items()):
            c[r["label"]] = c.get(r["label"], 0) + 1
    return c

table = {s: count(rows, split=s) for s in splits}
per_source = {(src, s): count(rows, source=src, split=s) for src in sources for s in splits}

# ---- print the table -----------------------------------------------------------------
cols = [f"{s}" for s in splits] + [f"{src}:{s}" for src in sources for s in splits] if len(sources) > 1 \
       else [f"{s}" for s in splits]
print("class " + "".join(f"{c:>18}" for c in cols) + "   flags")
for ch in CLASSES:
    vals = [table[s][ch] for s in splits]
    if len(sources) > 1:
        vals += [per_source[(src, s)][ch] for src in sources for s in splits]
    flags = []
    if table.get("train", {}).get(ch, 0) == 0 and table.get("val", {}).get(ch, 0) == 0:
        flags.append("MISSING")
    elif table.get("train", {}).get(ch, 0) < WEAK:
        flags.append("weak")
    if "val" in table and table["val"][ch] == 0:
        flags.append("no val")
    print(f"{ch:>5} " + "".join(f"{v:>18}" for v in vals) + "   " + ", ".join(flags))

# ---- totals and summary --------------------------------------------------------------
print("\ntotal " + "".join(f"{sum(table[s].values()):>18}" for s in splits))
weak    = [ch for ch in CLASSES if 0 < table.get("train", {}).get(ch, 0) < WEAK]
missing = [ch for ch in CLASSES if table.get("train", {}).get(ch, 0) + table.get("val", {}).get(ch, 0) == 0]
no_val  = [ch for ch in CLASSES if "val" in table and table["val"][ch] == 0]
print(f"\nweak (< {WEAK} train):", " ".join(weak) or "none")
print("no val tiles:      ", " ".join(no_val) or "none")
print("missing entirely:  ", " ".join(missing) or "none")

# ---- save the table ------------------------------------------------------------------
with open(DATA_DIR / "class_counts.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["class"] + cols)
    for ch in CLASSES:
        vals = [table[s][ch] for s in splits]
        if len(sources) > 1:
            vals += [per_source[(src, s)][ch] for src in sources for s in splits]
        w.writerow([ch] + vals)
print(f"\nsaved {DATA_DIR / 'class_counts.csv'}")
"""
hw_dataset_test.py  -  run a whole dataset split through the FPGA over UART

Usage:
  python3 hw_dataset_test.py Tiles test /dev/ttyUSB1 [muxnet_hw.npz]

  Tiles          folder with */labels.csv (columns: file, label, split, source)
  test           split to run (test / val / train)
  /dev/ttyUSB1   serial port (1 Mbaud)
  muxnet_hw.npz  optional: also runs the NumPy reference (Path B) and checks
                 hardware == NumPy on every tile (class and all 36 counts)

Writes hw_results_<split>.csv with one row per tile.
"""
import sys, time, struct, csv
from pathlib import Path
import numpy as np
import cv2
import serial

ROOT  = sys.argv[1] if len(sys.argv) > 1 else "Tiles"
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "test"
PORT  = sys.argv[3] if len(sys.argv) > 3 else "/dev/ttyUSB1"
REF   = sys.argv[4] if len(sys.argv) > 4 else None
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# ---------------- dataset (same rows as CharDataset) ----------------
rows, splits_seen = [], {}
csv_files = sorted(Path(ROOT).glob("*/labels.csv"))
for csv_path in csv_files:
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            splits_seen[r["split"]] = splits_seen.get(r["split"], 0) + 1
            if r["split"] == SPLIT:
                r["file"] = str(csv_path.parent / r["file"])
                rows.append(r)
print(f"found {len(csv_files)} labels.csv under '{ROOT}', splits: {splits_seen}")
print(f"{len(rows)} tiles in split '{SPLIT}'")
if not rows:
    sys.exit("no tiles to run: check the folder and the split name above")


# ---------------- optional NumPy reference (Path B) ----------------
def lut(t, a, b):                       # t[..., 4] = [d0, d1, d2, d3], index 2a + b
    return np.take_along_axis(t, (2 * a + b)[..., None].astype(np.int64), -1)[..., 0]

def np_conv(x, idx, luts):              # x (C,H,W) -> (K,H,W), window order c*9 + ky*3 + kx
    C, H, W = x.shape
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    win = np.stack([p[c, ky:ky + H, kx:kx + W] for c in range(C) for ky in range(3) for kx in range(3)], -1)
    out = []
    for k in range(len(idx)):
        s1 = [lut(np.broadcast_to(luts[k, j], win.shape[:2] + (4,)), win[..., idx[k, 2*j]], win[..., idx[k, 2*j+1]]) for j in range(8)]
        s2 = [lut(np.broadcast_to(luts[k, 8+m], win.shape[:2] + (4,)), s1[2*m], s1[2*m+1]) for m in range(4)]
        s3 = [lut(np.broadcast_to(luts[k, 12+m], win.shape[:2] + (4,)), s2[2*m], s2[2*m+1]) for m in range(2)]
        out.append(lut(np.broadcast_to(luts[k, 14], win.shape[:2] + (4,)), s3[0], s3[1]))
    return np.stack(out).astype(np.uint8)

def np_pool(x):                         # 2x2 OR
    C, H, W = x.shape
    return x.reshape(C, H // 2, 2, W // 2, 2).max((2, 4))

def np_dense(x, idx, luts):
    return lut(luts, x[idx[:, 0]], x[idx[:, 1]]).astype(np.uint8)

def np_forward(u8, hw):
    th = (64, 128, 192)
    x = np.stack([(u8 >= t) for t in th]).astype(np.uint8)
    x = np_pool(np_conv(x, hw["conv1_indices"], hw["conv1_luts"]))
    x = np_pool(np_conv(x, hw["conv2_indices"], hw["conv2_luts"]))
    x = x.reshape(-1)
    for n in ("fc1", "fc2", "fc3", "fc4"):
        x = np_dense(x, hw[f"{n}_indices"], hw[f"{n}_luts"])
    return x.reshape(36, 50).sum(1)

hw = np.load(REF) if REF else None


# ---------------- FPGA ----------------
def first_argmax(c, lo, hi):
    return lo + int(np.argmax(c[lo:hi]))

ser = serial.Serial(PORT, 1_000_000, timeout=0.5, exclusive=True)
time.sleep(0.1)

stats = {}                                   # source -> [n, raw_ok, fmt_ok]
n_bad_link = n_mismatch_ref = 0
rtts, out_rows = [], []
t_start = time.time()

for i, r in enumerate(rows):
    img = cv2.imread(r["file"], cv2.IMREAD_GRAYSCALE)
    assert img is not None and img.shape == (24, 16), f"bad tile {r['file']} {None if img is None else img.shape}"
    lab = CLASSES.index(str(r["label"]))

    ser.reset_input_buffer()
    t0 = time.perf_counter()
    ser.write(bytes([0xAA]) + img.astype(np.uint8).tobytes())
    rep = ser.read(48)
    rtts.append(time.perf_counter() - t0)

    if len(rep) != 48 or rep[0] != 0x55:
        n_bad_link += 1
        print(f"  link error on {r['file']} ({len(rep)} bytes)")
        continue

    cls = rep[1]
    counts = np.frombuffer(rep[4:40], np.uint8).astype(int)
    t_comp, t_tot = struct.unpack("<II", rep[40:48])
    fmt = first_argmax(counts, 0, 10) if lab < 10 else first_argmax(counts, 10, 36)

    if hw is not None:
        ref = np_forward(img, hw)
        if not np.array_equal(ref, counts):
            n_mismatch_ref += 1
            if n_mismatch_ref <= 5:
                print(f"  HW != NumPy on {r['file']}: hw class {cls}, ref class {int(np.argmax(ref))}")

    src = r.get("source", "all")
    s = stats.setdefault(src, [0, 0, 0])
    s[0] += 1; s[1] += int(cls == lab); s[2] += int(fmt == lab)
    out_rows.append([r["file"], src, CLASSES[lab], CLASSES[cls], CLASSES[fmt], rep[2], rep[3], t_comp, t_tot,
                     " ".join(map(str, counts))])

    if (i + 1) % 200 == 0:
        print(f"  {i + 1}/{len(rows)} done")

ser.close()

# ---------------- results ----------------
with open(f"hw_results_{SPLIT}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "source", "label", "hw_pred", "hw_pred_format", "best", "second",
                "t_compute_cyc", "t_total_cyc", "counts"])
    w.writerows(out_rows)

N   = sum(s[0] for s in stats.values())
raw = sum(s[1] for s in stats.values())
fmt = sum(s[2] for s in stats.values())
print(f"\n{'source':12s} {'n':>5s} {'raw':>8s} {'format':>8s}")
for src, (n, a, b) in sorted(stats.items()):
    print(f"{src:12s} {n:5d} {100*a/n:7.2f}% {100*b/n:7.2f}%")
print(f"{'ALL':12s} {N:5d} {100*raw/N:7.2f}% {100*fmt/N:7.2f}%")

print(f"\nlink errors: {n_bad_link}")
if hw is not None:
    print(f"hardware vs NumPy (all 36 counts): {N - n_mismatch_ref} / {N} identical")
print(f"PC round trip: mean {np.mean(rtts)*1e3:.2f} ms per tile, wall time {time.time()-t_start:.1f} s")
print(f"results -> hw_results_{SPLIT}.csv")
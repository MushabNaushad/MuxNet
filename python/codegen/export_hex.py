"""
export_hex.py  -  golden_vectors.npz  ->  .hex files for $readmemh

Usage:  python3 export_hex.py golden_vectors.npz hex/
Rule:   every word is written MSB-first in hex, with channel 0 / bit 0 at the LSB.
"""
import sys, os
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "golden_vectors.npz"
out = sys.argv[2] if len(sys.argv) > 2 else "hex"
os.makedirs(out, exist_ok=True)
d = np.load(src)
N = d["input_u8"].shape[0]


def pack(bits):
    """1-D array of 0/1 -> int, bits[0] at LSB."""
    v = 0
    for i, b in enumerate(bits):
        if b:
            v |= 1 << i
    return v


def digits(nbits):
    return (nbits + 3) // 4


def write(name, lines):
    with open(os.path.join(out, name), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{name:14s} {len(lines):6d} lines")


# ---------- sanity checks ----------
th = (64, 128, 192)
for c in range(3):
    assert (d["therm"][:, c] == (d["input_u8"][:, 0] >= th[c])).all(), f"therm ch{c} != >= {th[c]}"
assert (d["flat"] == d["pool2"].reshape(N, -1)).all(), "flat order != c*24 + y*4 + x"
print("sanity checks OK (therm order, flat order)")

# ---------- pixels: one byte per line, raster y then x ----------
write("pixels.hex", [f"{p:02x}" for p in d["input_u8"][:, 0].reshape(-1)])

# ---------- spatial stages: (N, C, H, W) -> one C-bit word per (y, x) ----------
for key in ["therm", "conv1", "pool1", "conv2", "pool2"]:
    a = d[key]
    n_, C, H, W = a.shape
    nd = digits(C)
    lines = []
    for n in range(N):
        for y in range(H):
            for x in range(W):
                lines.append(f"{pack(a[n, :, y, x]):0{nd}x}")
    write(f"{key}.hex", lines)

# ---------- wide vectors: one line per vector ----------
for key in ["flat", "fc1", "fc2", "fc3", "fc4"]:
    a = d[key]
    nd = digits(a.shape[1])
    write(f"{key}.hex", [f"{pack(a[n]):0{nd}x}" for n in range(N)])

# ---------- popcounts, preds, labels ----------
write("popcount.hex", [f"{int(v):02x}" for v in d["popcounts"].reshape(-1)])
write("pred.hex",     [f"{int(v):02x}" for v in d["preds"]])
write("labels.hex",   [f"{int(v):02x}" for v in d["true_labels"]])

print(f"\n{N} vectors written to {out}/")
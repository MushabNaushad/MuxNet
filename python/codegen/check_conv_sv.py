"""
check_conv_sv.py  -  evaluate a GENERATED conv .sv file in Python on the golden data

Usage:
  python3 check_conv_sv.py conv1 rtl/CNN/rtl/conv1.sv golden_vectors.npz
  python3 check_conv_sv.py conv2 rtl/CNN/rtl/conv2.sv golden_vectors.npz

conv1: input = golden therm  (20,3,24,16) -> compare with golden conv1
conv2: input = golden pool1  (20,16,12,8) -> compare with golden conv2
Windows are built exactly as training expects: x[c*9 + ky*3 + kx], zero padding.
If this PASSES, the .sv file is right and the bug is in window3x3 / packing / wrapper.
If this FAILS, the generator wrote the conv file wrong.
"""
import re, sys
import numpy as np

layer, sv_path, npz_path = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.load(npz_path)
src, ref = {"conv1": ("therm", "conv1"), "conv2": ("pool1", "conv2")}[layer]
inp, gold = d[src].astype(np.uint8), d[ref].astype(np.uint8)   # (N,C,H,W), (N,K,H,W)
N, C, H, W = inp.shape
K = gold.shape[1]

# ---- build windows: (N*H*W, C*9), order c*9 + ky*3 + kx ----
pad = np.pad(inp, ((0, 0), (0, 0), (1, 1), (1, 1)))
win = np.zeros((N, H, W, C * 9), np.uint8)
for c in range(C):
    for ky in range(3):
        for kx in range(3):
            win[:, :, :, c * 9 + ky * 3 + kx] = pad[:, c, ky:ky + H, kx:kx + W]
win = win.reshape(-1, C * 9)

# ---- parse the .sv ----
text = open(sv_path).read()
in_name = re.search(r"input\s+logic\s*\[[^\]]+\]\s*(\w+)", text).group(1)
out_name = re.search(r"output\s+logic\s*\[[^\]]+\]\s*(\w+)", text).group(1)
pat = re.compile(r"assign\s+(\w+)\s*\[\s*(\d+)\s*\]\s*=\s*lut2\s*\(\s*4'b\s*([01_]+)\s*,"
                 r"\s*(\w+)\s*\[\s*(\d+)\s*\]\s*,\s*(\w+)\s*\[\s*(\d+)\s*\]\s*\)")
assigns = pat.findall(text)
print(f"{sv_path}: input '{in_name}', output '{out_name}', {len(assigns)} lut2 assigns")

sig = {}                                     # (name, idx) -> array over all windows
for i in range(win.shape[1]):
    sig[(in_name, i)] = win[:, i]

todo = list(assigns)
while todo:
    left = []
    for lhs, li, bits, an, ai, bn, bi in todo:
        a, b = sig.get((an, int(ai))), sig.get((bn, int(bi)))
        if a is None or b is None:
            left.append((lhs, li, bits, an, ai, bn, bi))
            continue
        bits = bits.replace("_", "")
        table = np.array([int(bits[3 - k]) for k in range(4)], np.uint8)   # 4'b d3 d2 d1 d0
        sig[(lhs, int(li))] = table[2 * a + b]                             # index {a,b} = 2a+b
    if len(left) == len(todo):
        sys.exit(f"cannot resolve {len(left)} assigns, e.g. {left[0]}")
    todo = left

missing = [k for k in range(K) if (out_name, k) not in sig]
if missing:
    sys.exit(f"output bits never assigned: {missing}")

got = np.stack([sig[(out_name, k)] for k in range(K)], 1)                 # (M, K)
exp = gold.transpose(0, 2, 3, 1).reshape(-1, K)
bad = got != exp
print(f"words wrong: {bad.any(1).sum()} / {len(bad)}")
print("errors per output channel:", bad.sum(0).tolist())
print("PASS: generated file matches golden" if not bad.any() else "FAIL: generated file is wrong")

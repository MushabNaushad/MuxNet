import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

X_FILE     = Path("X_NPRS_dataset_samples.csv")  # the file with 400 pixel values per row
LABEL_FILE = Path("labels.npy")
OUT_DIR    = Path("Pakistani_chars")
TRANSPOSE  = False       # set True only if the check sheet shows sideways or mirrored characters
STRETCH_Y  = 1.75        # make every image 1.75x taller: square-squashed characters become plate-shaped
CLASSES    = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# ---- load pixels and labels -------------------------------------------------
def load_pixels(path):
    """Pixel rows from .npy, .mat, .csv or .txt -> array of shape (rows, 400)."""
    if path.suffix == ".npy":
        X = np.load(path)
    elif path.suffix == ".mat":
        from scipy.io import loadmat
        arrays = [v for k, v in loadmat(path).items() if not k.startswith("__")]
        X = max(arrays, key=lambda a: a.size)                 # the biggest array is the pixels
        if X.shape[0] == 400 and X.shape[-1] != 400:          # stored as (400, N): flip it
            X = X.T
    else:
        X = np.genfromtxt(path, delimiter=",")
        if X.ndim == 1 or X.shape[1] < 400:                   # not comma-separated: try spaces
            X = np.genfromtxt(path)
        X = X[~np.isnan(X).all(1)]                            # drop a header row if there was one
    X = X.reshape(len(X), -1).astype(float)
    if X.shape[1] == 401:                                     # an extra index column
        X = X[:, 1:]
    return X[:, :400]

X = load_pixels(X_FILE)
y = np.load(LABEL_FILE)
idx = y.argmax(1) if y.ndim == 2 else y.astype(int)           # one-hot -> class number
print("pixels:", X.shape, " labels:", y.shape)
assert len(X) == len(idx), "pixel rows and label rows don't match - wrong X_FILE?"

# ---- rows -> images ---------------------------------------------------------
count, empty, samples = {}, 0, []
for i, (row, c) in enumerate(zip(X, idx)):
    img = row.reshape(20, 20)
    if TRANSPOSE:
        img = img.T
    if img.max() <= 1:
        img = img * 255                                       # 0/1 -> 0/255
    img = img.astype(np.uint8)

    # stretch the whole image taller by one fixed factor (narrow characters stay narrow),
    # at 2x resolution so edges stay clean
    img = cv2.resize(img, (40, round(40 * STRETCH_Y)), interpolation=cv2.INTER_LINEAR)

    ys, xs = np.nonzero(img > 127)                            # tight crop to the ink
    if len(xs) == 0:
        empty += 1
        continue
    char = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    label = CLASSES[c]
    dest = OUT_DIR / label / f"pak_{i:04d}.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), char)
    count[label] = count.get(label, 0) + 1
    samples.append((char, label))

print("images per character:", dict(sorted(count.items())))
print("empty rows skipped:", empty)

# ---- check sheet: 100 random images with their labels -----------------------
rng = np.random.default_rng(0)
pick = rng.choice(len(samples), size=min(100, len(samples)), replace=False)
fig, axes = plt.subplots(10, 10, figsize=(10, 14))
for ax, k in zip(axes.flat, pick):
    char, label = samples[k]
    ax.imshow(char, cmap="gray", vmin=0, vmax=255)
    ax.set_title(label, fontsize=11, color="red")
    ax.axis("off")
for ax in axes.flat[len(pick):]:
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT_DIR / "check_pakistani.png", dpi=80)
print(f"saved {sum(count.values())} images and {OUT_DIR / 'check_pakistani.png'}")
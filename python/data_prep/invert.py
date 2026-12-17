import cv2
import numpy as np
from pathlib import Path

folder = Path(__file__).resolve().parent
fixed = 0

for path in sorted(folder.iterdir()):
    if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
        continue
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue

    # the character area = everything that isn't the pure-black padding of the 16x24 canvas
    rows = np.where(img.max(axis=1) > 0)[0]
    cols = np.where(img.max(axis=0) > 0)[0]
    if len(rows) == 0:
        continue
    y1, y2, x1, x2 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1

    img[y1:y2, x1:x2] = 255 - img[y1:y2, x1:x2]    # invert the character area, keep the black padding
    cv2.imwrite(str(path), img)                     # same name, replaces the file
    fixed += 1

print(f"done: {fixed} images inverted")
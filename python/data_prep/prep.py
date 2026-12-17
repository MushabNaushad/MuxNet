import cv2
import csv
import zlib
from pathlib import Path
import numpy as np

H = 128

img_dir = Path("Cropped")
output_dir = Path("Data/german")
output_dir.mkdir(parents=True, exist_ok=True)
count = {}
rows = []
decided = {"light": 0, "dark": 0, "asked": 0, "kept": 0}
dropped = {"unreadable": 0, "skipped by you": 0, "no character found": 0}

# -----------------------------------------------------------------------------------

def fit_and_center(crop, inner_w=14, inner_h=22, canvas_w=16, canvas_h=24):
    h, w = crop.shape[:2]

    # 1. Scale to fit inside 14x22 without stretching
    scale = min(inner_w / w, inner_h / h)
    new_w = min(inner_w, max(1, int(round(w * scale))))
    new_h = min(inner_h, max(1, int(round(h * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    # 2. Center on a black 16x24 canvas (shape is height x width -> 24 x 16)
    canvas = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    x_offset = (canvas_w - new_w) // 2
    y_offset = (canvas_h - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return canvas


def stretch(crop):
    # contrast stretch: 2nd percentile -> 0, 98th percentile -> 255
    lo, hi = np.percentile(crop, (2, 98))
    if hi - lo < 1:
        return crop
    return np.clip((crop.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def background_guess(gray):
    # 'light', 'dark', or None when it can't be decided.
    # Four patches near the corners must all agree, and agree with which colour covers
    # most of the image (the background usually covers more than the ink).
    g = cv2.medianBlur(gray, 3)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = g.shape
    dy, dx = max(1, int(0.04 * h)), max(1, int(0.04 * w))     # step in from the edge (skips a thin frame)
    ph, pw = max(2, int(0.12 * h)), max(2, int(0.12 * w))     # patch size
    patches = [g[dy:dy + ph, dx:dx + pw],           g[dy:dy + ph, w - dx - pw:w - dx],
               g[h - dy - ph:h - dy, dx:dx + pw],   g[h - dy - ph:h - dy, w - dx - pw:w - dx]]
    corners = [np.median(p) > t for p in patches]             # True = bright
    majority = (g > t).mean() > 0.5
    if all(corners) and majority:
        return "light"
    if not any(corners) and not majority:
        return "dark"
    return None


def ask_background(gray, name):
    # show the character big and ask
    big = cv2.resize(gray, (gray.shape[1] * 3, gray.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
    cv2.imshow("which background?", big)
    cv2.waitKey(1)
    while True:
        ans = input(f"{name}: background  l = light | d = dark | s = skip: ").strip().lower()
        if ans in ("l", "d", "s"):
            return {"l": "light", "d": "dark", "s": None}[ans]


# ----------------------------------------------------------------------------------------------

for letter in sorted(p for p in img_dir.iterdir() if p.is_dir()):
    for img_path in sorted(letter.iterdir()):
        label = letter.name.upper()
        dest_path = output_dir / label / f"{img_path.stem}.png"
        split = "val" if zlib.crc32(img_path.stem.encode()) % 100 < 10 else "train"

        # already made in an earlier run (keeps your hand-fixed tiles): just list it again
        if dest_path.exists():
            rows.append([dest_path.relative_to(output_dir).as_posix(), label, "german", split])
            count[label] = count.get(label, 0) + 1
            decided["kept"] += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            dropped["unreadable"] += 1
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        new_w = max(1, int(gray.shape[1] * H / gray.shape[0]))
        gray = cv2.resize(gray, (new_w, H), interpolation=cv2.INTER_AREA)

        # white ink on black: check 4 points + majority, ask only if they disagree
        bg = background_guess(gray)
        if bg is None:
            decided["asked"] += 1
            bg = ask_background(gray, f"{letter.name}/{img_path.name}")
            if bg is None:
                dropped["skipped by you"] += 1
                continue
        else:
            decided[bg] += 1
        if bg == "light":
            gray = 255 - gray

        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        n, _, stats, _ = cv2.connectedComponentsWithStats(thresh)

        # drop plate-frame pieces: a hollow box around the whole image, or a thin strip along an edge
        gh, gw = gray.shape
        regions = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            hollow_box = w > 0.9 * gw and h > 0.9 * gh and area < 0.25 * w * h
            # a frame strip lies ALONG an edge: thin across it and long along it
            # (a thin '1' or 'I' that only touches the top and bottom is kept)
            top_bottom_strip = (y == 0 or y + h == gh) and h < 0.1 * gh and w > 0.5 * gw
            left_right_strip = (x == 0 or x + w == gw) and w < 0.1 * gw and h > 0.5 * gh
            edge_strip = top_bottom_strip or left_right_strip
            if not (hollow_box or edge_strip):
                regions.append(stats[i])

        # box around every blob bigger than 5% of the largest one
        if not regions:
            dropped["no character found"] += 1
            continue
        biggest = max(r[4] for r in regions)
        keep = [r for r in regions if r[4] >= 0.05 * biggest]
        x1 = min(r[0] for r in keep)
        y1 = min(r[1] for r in keep)
        x2 = max(r[0] + r[2] for r in keep)
        y2 = max(r[1] + r[3] for r in keep)
        crop = gray[y1:y2, x1:x2]

        final = fit_and_center(stretch(crop))

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest_path), final)

        rows.append([dest_path.relative_to(output_dir).as_posix(), label, "german", split])
        count[label] = count.get(label, 0) + 1

cv2.destroyAllWindows()

with open(output_dir / "labels.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["file", "label", "source", "split"])
    writer.writerows(rows)

print("tiles per character:", dict(sorted(count.items())))
print("background decided:", decided)
print("dropped:", dropped)
print(f"saved {len(rows)} tiles to {output_dir}")
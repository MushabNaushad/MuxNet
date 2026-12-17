"""Phone camera -> plate detection (YOLO) -> character segmentation -> tiles -> FPGA.

python plate_segment.py http://192.168.1.50:8080/video     live phone stream
python plate_segment.py car.jpg                            one photo
python plate_segment.py clip.mp4                           recorded video
python plate_segment.py plate.jpg --plate-only             photo is already a cropped plate

FPGA options:  --port /dev/ttyUSB1   (default)     --no-fpga   segmentation only

Live window keys:  s = save current result,  q = quit
"""
import argparse
import os
import struct
import time

import cv2
import numpy as np

MODEL = "modelv2.pt"
MIN_CONF = 0.5            # YOLO confidence, same as raspberrypi_code.py
TILE_W, TILE_H = 16, 24   # tile size in pixels, 8-bit greyscale
BRIGHT_TEXT = True        # True: text near 255 on 0.  False: dark text on 255
VALID_COUNTS = (6, 7)     # 2 or 3 letters + 4 digits
WORK_SIDE = 220           # plate is rescaled to about WORK_SIDE^2 pixels of area

PORT = "/dev/ttyUSB1"     # Tang Nano 20K UART
BAUD = 1_000_000
FCLK = 27e6               # FPGA clock, for the cycle counters
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MIN_MARGIN = 6            # best - second below this = low confidence (~94% vs ~47%)


# ------------------------------------------------------------------ 0. FPGA link
class FPGA:
    """Mux-net classifier on the Tang Nano 20K.

    Request : 0xAA + 384 pixels (24 x 16, row by row)
    Reply   : 0x55, class, best, second, counts[36], t_compute (u32 LE), t_total (u32 LE)
    """

    def __init__(self, port=PORT, baud=BAUD):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.5, exclusive=True)
        time.sleep(0.1)
        self.ser.reset_input_buffer()

    def classify(self, tile):
        assert tile.shape == (TILE_H, TILE_W) and tile.dtype == np.uint8
        self.ser.reset_input_buffer()
        t0 = time.perf_counter()
        self.ser.write(bytes([0xAA]) + tile.tobytes())
        r = self.ser.read(48)
        rtt = time.perf_counter() - t0
        if len(r) != 48 or r[0] != 0x55:
            raise IOError(f"FPGA reply {len(r)} bytes")
        t_compute, t_total = struct.unpack("<II", r[40:48])
        return dict(cls=r[1], best=r[2], second=r[3],
                    counts=np.frombuffer(r[4:40], np.uint8).astype(int),
                    t_compute=t_compute, t_total=t_total, rtt=rtt)

    def close(self):
        self.ser.close()


def read_plate(fpga, tiles):
    """Classify every tile. Sri Lankan format: the last 4 are digits, the rest letters.

    Returns dict(raw, text, margins, low, fpga_us, link_ms, rtt_ms)
      raw   : FPGA argmax per tile
      text  : format-constrained reading (letters, then 4 digits)
      low   : indices of tiles whose margin is below MIN_MARGIN
    """
    outs = [fpga.classify(t) for t in tiles]
    n = len(tiles)
    raw, text, margins = "", "", []
    for i, o in enumerate(outs):
        c = o["counts"]
        lo, hi = (0, 10) if i >= n - 4 else (10, 36)        # digit or letter position
        group = c[lo:hi]
        k = lo + int(np.argmax(group))                       # first max, as in hardware
        top2 = np.sort(group)[-2:]                           # margin inside the allowed group
        raw += CLASSES[o["cls"]]
        text += CLASSES[k]
        margins.append(int(top2[1] - top2[0]))
    return dict(raw=raw, text=text, margins=margins,
                low=[i for i, m in enumerate(margins) if m < MIN_MARGIN],
                fpga_us=sum(o["t_compute"] for o in outs) / FCLK * 1e6,
                link_ms=sum(o["t_total"] for o in outs) / FCLK * 1e3,
                rtt_ms=sum(o["rtt"] for o in outs) * 1e3)


# ---------------------------------------------------------------- 1. detection
def plate_recognizer(model, frame):
    """Return [(x1, y1, x2, y2, confidence)], most confident first. frame is BGR."""
    boxes = model(frame, verbose=False, conf=MIN_CONF)[0].boxes
    found = [(*map(int, b.xyxy[0].tolist()), float(b.conf[0])) for b in boxes]
    return sorted(found, key=lambda p: -p[4])


def crop_plate(frame, box, pad=0.04):
    """Crop with a small margin so the end characters are not cut."""
    x1, y1, x2, y2 = box[:4]
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    h, w = frame.shape[:2]
    return frame[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]


# ------------------------------------------------------------- 2. binarisation
def normalise(crop):
    """Rescale, go to grey, and divide out shadows. Output: dark ink on white."""
    h, w = crop.shape[:2]
    aspect = min(w / h, 4.7)            # the widest real plate is 520 x 110 mm
    size = (round(WORK_SIDE * aspect ** 0.5), round(WORK_SIDE / aspect ** 0.5))
    interp = cv2.INTER_CUBIC if size[0] > w else cv2.INTER_AREA
    crop = cv2.resize(crop, size, interpolation=interp)
    # max(B,G,R) turns a yellow rear plate white, so both plate colours look alike
    grey = crop.max(axis=2) if crop.ndim == 3 else crop
    grey = cv2.GaussianBlur(grey, (5, 5), 0)
    # closing removes the thin dark strokes, leaving the local background level
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    background = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, k)
    out = cv2.divide(grey, background, scale=255)
    outside = np.where(background < 0.45 * np.median(background), 255, 0).astype(np.uint8)
    out[cv2.dilate(outside, np.ones((5, 5), np.uint8)) > 0] = 255   # dark car body
    return out


def binarise(grey, level, close):
    """Ink = 255. level scales Otsu's threshold, close bridges hatched strokes."""
    h, w = grey.shape                   # measure on the middle only, not the frame
    middle = grey[h // 5:h - h // 5, w // 12:w - w // 12].copy()
    t, _ = cv2.threshold(middle, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = np.where(grey < t * level, 255, 0).astype(np.uint8)
    if close:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k)
    return ink


# ------------------------------------------------------- 3. finding characters
def find_characters(ink):
    """Connected components -> list of (x, y, w, h, mask) for the main characters."""
    H = ink.shape[0]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    blobs = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if 0.18 * H < h < 0.9 * H and 0.8 < h / w * 1.6 and h / w < 8 \
                and 0.15 < area / (w * h) < 0.97:
            blobs.append((x, y, w, h, i))
    if not blobs:
        return []

    # The real characters share one height. Province letters, the dash, the fuel
    # letter and the emblem are smaller, so the largest same-height group wins.
    def group(ref):
        return [b for b in blobs if 0.82 * ref < b[3] < 1.2 * ref]
    best = max((group(b[3]) for b in blobs), key=lambda g: (len(g), np.mean([b[3] for b in g])))

    # Split touching characters at the thinnest column near the middle.
    height = np.median([b[3] for b in best])
    single = [b[2] for b in best if 0.35 * height < b[2] < 0.95 * height]
    typical = 1.08 * np.median(single) if len(single) >= 2 else 0.66 * height
    chars = []
    for x, y, w, h, i in best:
        mask = np.where(labels[y:y + h, x:x + w] == i, 255, 0).astype(np.uint8)
        parts = max(2, int(round(w / typical))) if w > 1.5 * typical else 1
        cuts = [0]
        for p in range(1, parts):
            c, r = int(w * p / parts), int(typical * 0.25)
            column_ink = (mask[:, c - r:c + r + 1] > 0).sum(axis=0)
            cuts.append(c - r + int(column_ink.argmin()))
        cuts.append(w)
        for a, b in zip(cuts, cuts[1:]):
            chars.append((x + a, y, b - a, h, mask[:, a:b]))
    return chars


def slope(chars):
    """Tilt of the text line, as dy/dx, from each character to its right neighbour."""
    found = []
    for a in chars:
        ax, ay = a[0] + a[2] / 2, a[1] + a[3] / 2
        right = [(c[0] + c[2] / 2 - ax, c[1] + c[3] / 2 - ay) for c in chars]
        right = [(dx, dy) for dx, dy in right
                 if 0.2 * a[3] < dx < 2.2 * a[3] and abs(dy) < 0.6 * dx]
        if right:
            dx, dy = min(right)
            found.append(dy / dx)
    return float(np.median(found)) if found else 0.0


def split_rows(chars):
    """Group characters into one or two text rows, top first, each left to right."""
    rows = []
    for c in sorted(chars, key=lambda c: c[1] + c[3] / 2):
        cy = c[1] + c[3] / 2
        if rows and abs(cy - np.mean([r[1] + r[3] / 2 for r in rows[-1]])) < 0.5 * c[3]:
            rows[-1].append(c)
        else:
            rows.append([c])
    rows = [r for r in rows if len(r) >= 2]     # a lone blob is a bolt or a frame edge
    rows = sorted(sorted(rows, key=len)[-2:], key=lambda r: r[0][1])
    return [sorted(r, key=lambda c: c[0]) for r in rows]


def read_rows(ink):
    """Find characters, then look again inside each text row only.

    Blanking everything above and below a row frees characters that touch the
    plate frame, a bolt, or the other row.
    """
    def frame_side(c):
        """A thin bar at the image edge, or one filling the whole band."""
        thin = c[2] < 0.35 * c[3]
        at_edge = c[0] <= 2 or c[0] + c[2] >= ink.shape[1] - 2
        return thin and (at_edge or c[3] >= bottom - top + margin)

    rows = []
    for row in split_rows(find_characters(ink)):
        top = np.median([c[1] for c in row])
        bottom = np.median([c[1] + c[3] for c in row])
        margin = 0.03 * (bottom - top)
        band = ink.copy()
        band[:max(0, int(top - margin))] = 0
        band[int(bottom + margin) + 1:] = 0
        again = split_rows(find_characters(band)) + [row]
        again = [[c for c in r if not frame_side(c)] for r in again]
        rows.append(max(again, key=len))
    rows = [r for r in rows if r]
    # The emblem and province letter can fuse into a blob as tall as a character.
    # It sits at the far left, so drop from there if there are too many.
    if rows:
        rows[0] = rows[0][-(3 if len(rows) == 2 else 7):]
    if len(rows) == 1 and len(rows[0]) == 7:
        left, right = rows[0][2], rows[0][3]        # a dash here means only 2 letters
        if right[0] - (left[0] + left[2]) > 0.85 * left[3]:
            rows[0] = rows[0][1:]
    return [c for r in rows for c in r]


def plausibility(chars, plate_area):
    """Higher is better. Penalises a wrong count, uneven heights and broken slivers,
    and rewards characters that cover more of the plate (fragments cover little)."""
    h = np.array([c[3] for c in chars], float)
    w = np.array([c[2] for c in chars], float)
    miss = min(abs(len(chars) - n) for n in VALID_COUNTS)
    slivers = np.mean(w / h < 0.3)
    slabs = np.mean(w / h > 1.0)
    overlap = sum(max(0, a[0] + a[2] - b[0]) for a, b in zip(chars, chars[1:])
                  if b[0] > a[0]) / h.sum()
    return -miss - 2 * h.std() / h.mean() - 1.5 * slivers - 2 * slabs - 4 * overlap \
        - abs(np.median(w / h) - 0.6) + 2 * min(0.5, (w * h).sum() / plate_area)


# ------------------------------------------------------------------- 4. tiles
def make_tile(grey, char, chars):
    """One character as a TILE_H x TILE_W uint8 array (0..255), centred, aspect kept."""
    x, y, w, h, mask = char
    pad = 3
    H, W = grey.shape
    y0, y1, x0, x1 = max(0, y - pad), min(H, y + h + pad), max(0, x - pad), min(W, x + w + pad)
    ink = 255 - grey[y0:y1, x0:x1]

    # Keep everything inside the box (faint strokes can break off in the binary
    # image) plus the soft edge just outside it, but blank neighbouring characters.
    own, others = np.zeros(grey.shape, np.uint8), np.zeros(grey.shape, np.uint8)
    own[y:y + h, x:x + w] = mask
    for c in chars:
        if c is not char:
            part = others[c[1]:c[1] + c[3], c[0]:c[0] + c[2]]
            np.maximum(part, c[4], out=part)
    keep = cv2.dilate(own, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    keep[y:y + h, x:x + w] = 255
    keep[(others > 0) & (own == 0)] = 0
    own, keep = own[y0:y1, x0:x1], keep[y0:y1, x0:x1]
    ink = np.where(keep > 0, ink, 0).astype(np.float32)

    # Faint and bold plates both get the full 0..255 range.
    ink = np.clip(ink * (255 / max(1.0, np.percentile(ink[own > 0], 90))), 0, 255)

    s = min((TILE_W - 2) / w, (TILE_H - 2) / h)
    size = (min(TILE_W, max(1, round(ink.shape[1] * s))), min(TILE_H, max(1, round(ink.shape[0] * s))))
    small = cv2.resize(ink, size, interpolation=cv2.INTER_AREA).round().astype(np.uint8)
    tile = np.zeros((TILE_H, TILE_W), np.uint8)
    top, left = (TILE_H - size[1]) // 2, (TILE_W - size[0]) // 2
    tile[top:top + size[1], left:left + size[0]] = small
    return tile if BRIGHT_TEXT else 255 - tile


def segment_characters(crop):
    """Cropped plate -> dict(tiles, boxes, plate, ink, valid).

    tiles : list of TILE_H x TILE_W uint8 arrays (0..255) in reading order
    valid : True when the character count fits a Sri Lankan plate
    """
    grey = normalise(crop)

    # Straighten using the first-pass characters, then segment again.
    tilt = slope(find_characters(binarise(grey, 1.0, 3)))
    if abs(tilt) > 0.01:
        h, w = grey.shape
        shear = np.float32([[1, 0, 0], [-tilt, 1, tilt * w / 2]])
        grey = cv2.warpAffine(grey, shear, (w, h), borderValue=255)

    # One threshold never suits every plate: try a few, keep the most plausible.
    best, best_score = ([], None), -1e9
    for close in (3, 0, 5):
        for level in (1.0, 0.9, 1.1, 1.2, 0.8, 0.7):
            ink = binarise(grey, level, close)
            chars = read_rows(ink)
            if not chars:
                continue
            score = plausibility(chars, ink.size) - 0.1 * abs(level - 1)
            if score > best_score:
                best, best_score = (chars, ink), score
    chars, ink = best
    return dict(tiles=[make_tile(grey, c, chars) for c in chars],
                boxes=[tuple(int(v) for v in c[:4]) for c in chars],
                plate=grey, ink=ink if ink is not None else np.zeros_like(grey),
                valid=len(chars) in VALID_COUNTS)


# ------------------------------------------------------------ display and save
def result_image(result):
    """Straightened plate with boxes, the binary image, and the tiles below."""
    plate = cv2.cvtColor(result["plate"], cv2.COLOR_GRAY2BGR)
    colour = (0, 170, 0) if result["valid"] else (0, 0, 255)
    for x, y, w, h in result["boxes"]:
        cv2.rectangle(plate, (x, y), (x + w, y + h), colour, 2)
    rows = [plate, cv2.cvtColor(result["ink"], cv2.COLOR_GRAY2BGR)]
    if result["tiles"]:
        big = [cv2.resize(t, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
               for t in result["tiles"]]           # enlarged for viewing only
        strip = np.hstack([cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=90)
                           for t in big])
        rows.append(cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR))
    if result.get("read"):                     # FPGA reading, low-confidence characters in red
        rd = result["read"]
        bar = np.full((40, max(r.shape[1] for r in rows), 3), 30, np.uint8)
        x = 8
        for i, ch in enumerate(rd["text"]):
            col = (0, 0, 255) if i in rd["low"] else (0, 255, 0)
            cv2.putText(bar, ch, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
            x += 24
        cv2.putText(bar, f"FPGA {rd['fpga_us']:.1f}us  link {rd['link_ms']:.1f}ms  "
                         f"rtt {rd['rtt_ms']:.1f}ms", (x + 10, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        rows.append(bar)
    width = max(r.shape[1] for r in rows)
    return np.vstack([cv2.copyMakeBorder(r, 0, 4, 0, width - r.shape[1],
                                         cv2.BORDER_CONSTANT, value=(60, 60, 60)) for r in rows])


def save_result(result, folder="output"):
    path = os.path.join(folder, time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1000000:06d}")
    os.makedirs(path)
    cv2.imwrite(os.path.join(path, "result.png"), result_image(result))
    for i, tile in enumerate(result["tiles"]):
        cv2.imwrite(os.path.join(path, f"char_{i}.png"), tile)
        np.savetxt(os.path.join(path, f"char_{i}.txt"), tile, fmt="%3d")    # integers
        np.savetxt(os.path.join(path, f"char_{i}.hex"), tile.reshape(-1, 1), fmt="%02x")  # $readmemh
    if result.get("read"):
        rd = result["read"]
        with open(os.path.join(path, "reading.txt"), "w") as f:
            f.write(f"text    {rd['text']}\nraw     {rd['raw']}\nmargins {rd['margins']}\n"
                    f"low     {rd['low']}\nfpga_us {rd['fpga_us']:.2f}\n"
                    f"link_ms {rd['link_ms']:.3f}\nrtt_ms  {rd['rtt_ms']:.2f}\n")
    print("saved", path)


def classify_result(fpga, result):
    """Send the tiles of a valid segmentation to the FPGA and store the reading."""
    if fpga is None or not result["valid"]:
        return result
    try:
        result["read"] = read_plate(fpga, result["tiles"])
        rd = result["read"]
        flag = "" if not rd["low"] else f"  low confidence at {rd['low']}"
        print(f"plate {rd['text']}  (raw {rd['raw']})  FPGA {rd['fpga_us']:.1f} us  "
              f"link {rd['link_ms']:.1f} ms  round trip {rd['rtt_ms']:.1f} ms{flag}")
    except IOError as e:
        print("FPGA:", e)
    return result


def process_frame(model, frame, fpga=None):
    """Full chain for one frame. Returns (box, result), or (None, None) if no plate."""
    plates = plate_recognizer(model, frame)
    if not plates:
        return None, None
    return plates[0], classify_result(fpga, segment_characters(crop_plate(frame, plates[0])))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--plate-only", action="store_true", help="skip YOLO")
    ap.add_argument("--port", default=PORT, help="FPGA serial port")
    ap.add_argument("--no-fpga", action="store_true", help="segmentation only")
    args = ap.parse_args()

    fpga = None
    if not args.no_fpga:
        try:
            fpga = FPGA(args.port)
            print("FPGA on", args.port)
        except Exception as e:
            print(f"FPGA not available ({e}), segmentation only")

    if args.plate_only:
        image = cv2.imread(args.source)
        if image is None:
            raise SystemExit(f"cannot read {args.source}")
        result = classify_result(fpga, segment_characters(image))
        print(f"{len(result['tiles'])} characters, valid={result['valid']}")
        return save_result(result)

    from ultralytics import YOLO
    model = YOLO(args.model)

    if args.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        image = cv2.imread(args.source)
        if image is None:
            raise SystemExit(f"cannot read {args.source}")
        box, result = process_frame(model, image, fpga)
        if result is None:
            raise SystemExit("no plate found")
        print(f"plate {box[4]:.2f}, {len(result['tiles'])} characters, valid={result['valid']}")
        return save_result(result)

    live = "://" in args.source
    if live:
        from phone_cam import PhoneCam
        video = PhoneCam(args.source)       # always the newest frame
    else:
        video = cv2.VideoCapture(args.source)
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                if live:
                    print("waiting for the phone...")
                    continue
                break
            box, result = process_frame(model, frame, fpga)
            if result is not None:
                x1, y1, x2, y2, conf = box
                label = result["read"]["text"] if result.get("read") else f"{conf:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("characters", result_image(result))
            cv2.imshow("camera", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s") and result is not None:
                save_result(result)
            if key == ord("q"):
                break
    finally:
        video.release()
        cv2.destroyAllWindows()
        if fpga is not None:
            fpga.close()


if __name__ == "__main__":
    main()
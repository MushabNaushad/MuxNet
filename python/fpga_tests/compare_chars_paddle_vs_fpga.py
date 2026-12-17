#!/usr/bin/env python3
"""
Character-level benchmark: Path A (PaddleOCR) vs Path C (Tang Nano 20K FPGA)
Run from the main project root folder (containing `data/` and `Model/`).

Examples:
    # Run on raw cropped characters under data/raw/ (200 sampled per dataset for a quick run)
    python compare_chars_paddle_vs_fpga.py --port /dev/ttyUSB1 --max-per-source 200

    # Run on ALL cropped characters under data/raw/
    python compare_chars_paddle_vs_fpga.py --port /dev/ttyUSB1 --max-per-source 0

    # Run on the exact 1,820 validation tiles in Model/Tiles/
    python compare_chars_paddle_vs_fpga.py --source tiles --split val --port /dev/ttyUSB1
"""

import argparse
import csv
import random
import re
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import serial

CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CLASS_SET = set(CLASSES)
CLK_HZ = 27_000_000
HDR_RAW = 0xAA
HDR_PACKED = 0xAB
HDR_REPLY = 0x55
REPLY_LEN = 48
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


# ---------------------------------------------------------------------------
# Dataset discovery (run from main root folder)
# ---------------------------------------------------------------------------
def discover_raw_cropped(root: Path) -> list[tuple[str, str, Path]]:
    """
    Collect (source_name, true_label, img_path) from cropped character folders
    under `data/raw/` (german, indonesian, lp if present).
    """
    candidates = [
        ("german", root / "data/raw/german_lp_chars/Cropped"),
        ("indonesian", root / "data/raw/indonesian/Cropped_indonesian/all"),
        ("indonesian", root / "data/raw/indonesian/Cropped_indonesian"),
        ("lp", root / "data/raw/lp/Cropped"),
        ("lp", root / "data/raw/lpchars/Cropped"),
        ("lp", root / "data/raw/lpchars"),
    ]

    items = []
    seen_sources = set()

    for source_name, base_dir in candidates:
        if source_name in seen_sources or not base_dir.is_dir():
            continue
        found = _scan_class_folders(source_name, base_dir)
        if found:
            items.extend(found)
            seen_sources.add(source_name)

    # Also auto-scan any other `*cropped*` folder under data/raw/
    raw_root = root / "data/raw"
    if raw_root.is_dir():
        for d in sorted(raw_root.rglob("*")):
            if not d.is_dir():
                continue
            name_low = d.name.lower()
            if "cropped" not in name_low:
                continue
            if any(p.name.lower() == "german_cleaned" for p in [d, *d.parents]):
                continue
            src = d.relative_to(raw_root).parts[0].lower()
            if "german" in src:
                src = "german"
            elif "indonesian" in src:
                src = "indonesian"
            elif "lp" in src:
                src = "lp"
            if src in seen_sources:
                continue
            found = _scan_class_folders(src, d)
            if found:
                items.extend(found)
                seen_sources.add(src)

    return items


def _scan_class_folders(source_name: str, base_dir: Path) -> list[tuple[str, str, Path]]:
    found = []
    for sub in sorted(base_dir.iterdir()):
        if not sub.is_dir():
            continue
        label = sub.name.upper()
        if label not in CLASS_SET:
            continue
        for f in sorted(sub.iterdir()):
            if f.is_file() and f.suffix.lower() in IMG_EXTS:
                found.append((source_name, label, f))
    return found


def discover_model_tiles(root: Path, split: str = "val") -> list[tuple[str, str, Path]]:
    """
    Collect (source_name, true_label, img_path) from `Model/Tiles/*/labels.csv`.
    Set split='all' to include both train and val.
    """
    tiles_root = root / "Model/Tiles"
    items = []
    for csv_path in sorted(tiles_root.glob("*/labels.csv")):
        src_dir = csv_path.parent
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row_split = row.get("split", "").strip().lower()
                if split != "all" and row_split != split:
                    continue
                label = row["label"].strip().upper()
                if label not in CLASS_SET:
                    continue
                img_path = src_dir / row["file"].strip()
                if not img_path.is_file():
                    img_path = src_dir / label / Path(row["file"].strip()).name
                if img_path.is_file():
                    src = row.get("source", src_dir.name).strip() or src_dir.name
                    items.append((src, label, img_path))
    return items


def sample_per_source(
    items: list[tuple[str, str, Path]], max_per_source: int, seed: int
) -> list[tuple[str, str, Path]]:
    if max_per_source <= 0:
        return items
    rng = random.Random(seed)
    by_src = defaultdict(list)
    for it in items:
        by_src[it[0]].append(it)
    out = []
    for src in sorted(by_src):
        bucket = by_src[src]
        if len(bucket) > max_per_source:
            bucket = rng.sample(bucket, max_per_source)
        out.extend(bucket)
    return out


# ---------------------------------------------------------------------------
# Preprocessing for FPGA (16x24 grayscale, bright text on dark background)
# ---------------------------------------------------------------------------
def to_fpga_tile(img_bgr: np.ndarray, already_normalized: bool = False) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    if already_normalized and gray.shape == (24, 16):
        return gray.astype(np.uint8)

    # Polarity check: border pixels should be dark (< 128); invert if bright background
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if float(np.median(border)) > 127.0:
        gray = 255 - gray

    # Aspect-preserving resize + center on 16x24 dark canvas
    h, w = gray.shape[:2]
    if (h, w) == (24, 16):
        return gray.astype(np.uint8)
    scale = min(16.0 / max(w, 1), 24.0 / max(h, 1))
    nw = max(1, min(16, int(round(w * scale))))
    nh = max(1, min(24, int(round(h * scale))))
    resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((24, 16), dtype=np.uint8)
    y0 = (24 - nh) // 2
    x0 = (16 - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


# ---------------------------------------------------------------------------
# FPGA UART client (0xAB 2-bit packed or 0xAA raw)
# ---------------------------------------------------------------------------
def pack_2bit(tile_u8: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(tile_u8, dtype=np.uint8).reshape(-1)
    q = (flat >> 6).reshape(96, 4)
    packed = q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)
    return packed.astype(np.uint8).tobytes()


class MuxNetFPGA:
    def __init__(self, port: str, baud: int = 1_000_000, packed: bool = True):
        self.packed = packed
        self.ser = serial.Serial(port=port, baudrate=baud, timeout=0.5, exclusive=True)
        time.sleep(0.05)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

    def close(self):
        self.ser.close()

    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.ser.read(n - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)

    def classify(self, tile_u8: np.ndarray) -> dict:
        if self.packed:
            frame = bytes([HDR_PACKED]) + pack_2bit(tile_u8)
        else:
            frame = bytes([HDR_RAW]) + np.ascontiguousarray(tile_u8, dtype=np.uint8).tobytes()

        t0 = time.perf_counter()
        self.ser.write(frame)
        self.ser.flush()
        reply = self._read_exact(REPLY_LEN)
        rtt_ms = (time.perf_counter() - t0) * 1000.0

        if len(reply) != REPLY_LEN:
            self.ser.reset_input_buffer()
            raise TimeoutError(f"Short FPGA reply: {len(reply)}/{REPLY_LEN} bytes")

        fields = struct.unpack("<BBBB36BII", reply)
        if fields[0] != HDR_REPLY:
            self.ser.reset_input_buffer()
            raise ValueError(f"Bad FPGA header: 0x{fields[0]:02X}")

        counts = np.array(fields[4:40], dtype=np.uint8)
        return {
            "cls": fields[1],
            "pred": CLASSES[fields[1]],
            "best": fields[2],
            "second": fields[3],
            "margin": int(fields[2]) - int(fields[3]),
            "counts": counts,
            "t_compute": fields[40],
            "t_total": fields[41],
            "rtt_ms": rtt_ms,
        }


def format_constrained_pred(counts: np.ndarray, true_label: str) -> str:
    """Argmax over digits for digit labels, letters for letter labels."""
    if true_label.isdigit():
        return CLASSES[int(np.argmax(counts[:10]))]
    return CLASSES[10 + int(np.argmax(counts[10:]))]


# ---------------------------------------------------------------------------
# PaddleOCR single-character recognizer (supports 3.x TextRecognition & 2.x)
# ---------------------------------------------------------------------------
class PaddleCharOCR:
    def __init__(self, lang: str = "en"):
        self.mode = None
        try:
            # PaddleOCR 3.x recognition-only pipeline (best for single-char crops)
            from paddleocr import TextRecognition
            self.rec = TextRecognition()
            self.mode = "v3_rec"
        except Exception:
            from paddleocr import PaddleOCR
            try:
                self.ocr = PaddleOCR(
                    lang=lang,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                )
                self.mode = "v3_full" if hasattr(self.ocr, "predict") else "v2_rec"
            except TypeError:
                self.ocr = PaddleOCR(use_angle_cls=False, lang=lang, show_log=False)
                self.mode = "v2_rec"

    def recognize(self, img_bgr: np.ndarray) -> tuple[str, float]:
        # Upscale tiny tiles slightly and add a small border so PaddleOCR's recognizer sees clear glyphs
        h, w = img_bgr.shape[:2]
        if h < 32:
            scale = 32.0 / max(h, 1)
            img_in = cv2.resize(img_bgr, (max(1, int(round(w * scale))), 32), interpolation=cv2.INTER_CUBIC)
        else:
            img_in = img_bgr
        img_in = cv2.copyMakeBorder(img_in, 4, 4, 4, 4, cv2.BORDER_REPLICATE)

        t0 = time.perf_counter()
        text = ""
        if self.mode == "v3_rec":
            res = self.rec.predict(img_in)
            if res:
                item = res[0]
                text = item.get("rec_text", "") if isinstance(item, dict) else getattr(item, "rec_text", "")
        elif self.mode == "v3_full":
            res = self.ocr.predict(img_in)
            texts = []
            for r in res:
                rt = r.get("rec_texts", []) if isinstance(r, dict) else getattr(r, "rec_texts", [])
                texts.extend(rt)
            text = "".join(texts)
        else:
            res = self.ocr.ocr(img_in, det=False, rec=True, cls=False)
            if res and res[0]:
                text = res[0][0][0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        cleaned = re.sub(r"[^A-Z0-9]", "", str(text).upper())
        pred = cleaned[0] if cleaned else ""
        return pred, elapsed_ms


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="Main project root folder")
    ap.add_argument("--source", choices=["raw", "tiles"], default="raw",
                    help="'raw' = data/raw/*/Cropped*, 'tiles' = Model/Tiles/*")
    ap.add_argument("--split", choices=["val", "train", "all"], default="val",
                    help="Used only with --source tiles")
    ap.add_argument("--max-per-source", type=int, default=200,
                    help="Max characters per source (0 = evaluate every image)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--port", default="/dev/ttyUSB1")
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--raw-uart", action="store_true", help="Use 0xAA (384B) instead of 0xAB (96B packed)")
    ap.add_argument("--out-csv", default="char_comparison.csv")
    ap.add_argument("--out-md", default="char_comparison_report.md")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if args.source == "raw":
        items = discover_raw_cropped(root)
    else:
        items = discover_model_tiles(root, split=args.split)

    if not items:
        sys.exit(f"No character images found for --source {args.source} under {root}")

    items = sample_per_source(items, args.max_per_source, args.seed)
    by_src_counts = defaultdict(int)
    for src, _, _ in items:
        by_src_counts[src] += 1
    print(f"Loaded {len(items)} character images: {dict(by_src_counts)}")

    paddle = PaddleCharOCR(lang="en")
    print(f"PaddleOCR backend: {paddle.mode}")
    # Warm-up
    paddle.recognize(np.zeros((32, 24, 3), dtype=np.uint8))

    fpga = MuxNetFPGA(port=args.port, baud=args.baud, packed=not args.raw_uart)
    already_norm = args.source == "tiles"

    rows = []
    try:
        for idx, (src, true_label, img_path) in enumerate(items, 1):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue

            # Path A: PaddleOCR
            p_pred, p_ms = paddle.recognize(img_bgr)

            # Path C: FPGA
            t_pre0 = time.perf_counter()
            tile = to_fpga_tile(img_bgr, already_normalized=already_norm)
            pre_ms = (time.perf_counter() - t_pre0) * 1000.0
            res = fpga.classify(tile)
            f_pred = res["pred"]
            f_fmt = format_constrained_pred(res["counts"], true_label)

            rows.append({
                "source": src,
                "file": str(img_path.relative_to(root)),
                "true_label": true_label,
                "paddle_pred": p_pred,
                "paddle_ok": int(p_pred == true_label),
                "paddle_ms": round(p_ms, 3),
                "fpga_pred": f_pred,
                "fpga_ok": int(f_pred == true_label),
                "fpga_fmt_pred": f_fmt,
                "fpga_fmt_ok": int(f_fmt == true_label),
                "fpga_margin": res["margin"],
                "fpga_pre_ms": round(pre_ms, 3),
                "fpga_rtt_ms": round(res["rtt_ms"], 3),
                "fpga_onchip_ms": round(res["t_total"] / CLK_HZ * 1e3, 4),
                "fpga_compute_us": round(res["t_compute"] / CLK_HZ * 1e6, 2),
            })

            if idx % 50 == 0 or idx == len(items):
                p_acc = 100.0 * sum(r["paddle_ok"] for r in rows) / len(rows)
                f_acc = 100.0 * sum(r["fpga_ok"] for r in rows) / len(rows)
                print(f"[{idx}/{len(items)}] Paddle={p_acc:.1f}% ({p_ms:.1f} ms) | FPGA={f_acc:.1f}% ({res['rtt_ms']:.1f} ms)")
    finally:
        fpga.close()

    if not rows:
        sys.exit("No images processed.")

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Generate Markdown report
    def summarize(subset):
        n = len(subset)
        return {
            "n": n,
            "p_acc": 100.0 * sum(r["paddle_ok"] for r in subset) / n,
            "f_raw": 100.0 * sum(r["fpga_ok"] for r in subset) / n,
            "f_fmt": 100.0 * sum(r["fpga_fmt_ok"] for r in subset) / n,
            "p_ms": float(np.mean([r["paddle_ms"] for r in subset])),
            "f_rtt": float(np.mean([r["fpga_rtt_ms"] for r in subset])),
            "f_chip": float(np.mean([r["fpga_onchip_ms"] for r in subset])),
            "f_comp": float(np.mean([r["fpga_compute_us"] for r in subset])),
        }

    uart_mode = "RAW 0xAA (384B)" if args.raw_uart else "PACKED 0xAB (96B)"
    all_s = summarize(rows)
    speedup_rtt = all_s["p_ms"] / max(all_s["f_rtt"], 1e-6)
    speedup_chip = all_s["p_ms"] / max(all_s["f_chip"], 1e-6)
    speedup_core = (all_s["p_ms"] * 1000.0) / max(all_s["f_comp"], 1e-6)

    md = [
        "# Character Recognition Comparison: PaddleOCR vs. Tang Nano 20K Mux-Net",
        "",
        f"- **Dataset source:** `--source {args.source}` ({all_s['n']} characters)",
        f"- **UART mode:** `{uart_mode}` on `{args.port}` @ `{args.baud}` baud",
        f"- **PaddleOCR backend:** `{paddle.mode}`",
        "",
        "## Accuracy by Source",
        "",
        "| Source | n | PaddleOCR | FPGA (Raw) | FPGA (Format-Constrained) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for src in sorted(by_src_counts):
        sub = [r for r in rows if r["source"] == src]
        if not sub:
            continue
        s = summarize(sub)
        md.append(f"| {src} | {s['n']} | {s['p_acc']:.2f}% | {s['f_raw']:.2f}% | {s['f_fmt']:.2f}% |")
    md.append(
        f"| **All** | **{all_s['n']}** | **{all_s['p_acc']:.2f}%** | **{all_s['f_raw']:.2f}%** | **{all_s['f_fmt']:.2f}%** |"
    )

    md.extend([
        "",
        "## Latency Summary (mean per character)",
        "",
        "| Path / Stage | Mean Latency | Speedup vs. PaddleOCR |",
        "| :--- | ---: | ---: |",
        f"| **Path A: PaddleOCR** | {all_s['p_ms']:.2f} ms | 1.00x |",
        f"| **Path C: FPGA Host UART RTT** | {all_s['f_rtt']:.2f} ms | {speedup_rtt:.2f}x |",
        f"| **Path C: FPGA On-Chip (`t_total`)** | {all_s['f_chip']:.3f} ms | {speedup_chip:.1f}x |",
        f"| **Path C: FPGA Compute (`t_compute`)** | {all_s['f_comp']:.2f} us | {speedup_core:,.0f}x |",
    ])

    report = "\n".join(md) + "\n"
    Path(args.out_md).write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved: {args.out_csv} and {args.out_md}")


if __name__ == "__main__":
    main()
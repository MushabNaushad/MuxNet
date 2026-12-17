#!/usr/bin/env python3
"""
Hardware verification & benchmark for dual-mode (0xAA raw / 0xAB 2-bit packed)
Mux-Net UART protocol on Tang Nano 20K.

Usage:
    python hw_test_packed.py golden_vectors.npz /dev/ttyUSB1 5
    python hw_test_packed.py golden_vectors.npz /dev/ttyUSB1 5 --mode packed
"""

import argparse
import struct
import sys
import time
import numpy as np
import serial

CLK_HZ = 27_000_000
BAUD = 1_000_000
HDR_RAW = 0xAA
HDR_PACKED = 0xAB
HDR_REPLY = 0x55
REPLY_LEN = 48


def pack_2bit(tile_u8: np.ndarray) -> bytes:
    """Pack 384 raster uint8 pixels into 96 bytes (LSB-first: p0 in [1:0])."""
    flat = np.ascontiguousarray(tile_u8, dtype=np.uint8).reshape(-1)
    assert flat.size == 384, f"Expected 384 pixels, got {flat.size}"
    q = (flat >> 6).reshape(96, 4)
    packed = q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)
    return packed.astype(np.uint8).tobytes()


def expected_top2(counts: np.ndarray) -> tuple[int, int]:
    """Match classify.sv strict-> scan from class 0 to 35."""
    best, second = 0, 0
    for c in counts:
        v = int(c)
        if v > best:
            second = best
            best = v
        elif v > second:
            second = v
    return best, second


def read_exact(ser: serial.Serial, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = ser.read(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def send_and_recv(ser: serial.Serial, tile_u8: np.ndarray, packed: bool):
    if packed:
        frame = bytes([HDR_PACKED]) + pack_2bit(tile_u8)
    else:
        frame = bytes([HDR_RAW]) + np.ascontiguousarray(tile_u8, dtype=np.uint8).tobytes()

    t0 = time.perf_counter()
    ser.write(frame)
    ser.flush()
    reply = read_exact(ser, REPLY_LEN)
    rtt_ms = (time.perf_counter() - t0) * 1000.0

    if len(reply) != REPLY_LEN:
        raise TimeoutError(f"Short reply: got {len(reply)}/{REPLY_LEN} bytes")

    fields = struct.unpack("<BBBB36BII", reply)
    hdr = fields[0]
    cls = fields[1]
    best = fields[2]
    second = fields[3]
    counts = np.array(fields[4:40], dtype=np.uint8)
    t_compute = fields[40]
    t_total = fields[41]

    if hdr != HDR_REPLY:
        raise ValueError(f"Bad reply header: 0x{hdr:02X} (expected 0x{HDR_REPLY:02X})")

    return cls, best, second, counts, t_compute, t_total, rtt_ms


def run_benchmark(ser, inputs, exp_counts_all, exp_preds, passes: int, packed: bool):
    tag = "PACKED (0xAB, 96B)" if packed else "RAW (0xAA, 384B)"
    n_vec = len(exp_preds)
    ok = 0
    total = n_vec * passes
    t_comp_list = []
    t_tot_list = []
    rtt_list = []

    print(f"\n--- {tag}: {n_vec} vectors x {passes} passes = {total} frames ---")
    for p in range(passes):
        for i in range(n_vec):
            tile = inputs[i].reshape(24, 16)
            exp_cls = int(exp_preds[i])
            exp_cnt = exp_counts_all[i].astype(np.uint8)
            exp_best, exp_second = expected_top2(exp_cnt)

            try:
                cls, best, second, counts, t_comp, t_tot, rtt_ms = send_and_recv(
                    ser, tile, packed=packed
                )
            except Exception as e:
                print(f"FAIL [{tag}] pass {p} vec {i}: {e}")
                ser.reset_input_buffer()
                continue

            match = (
                cls == exp_cls
                and best == exp_best
                and second == exp_second
                and np.array_equal(counts, exp_cnt)
            )
            if match:
                ok += 1
                t_comp_list.append(t_comp)
                t_tot_list.append(t_tot)
                rtt_list.append(rtt_ms)
            else:
                print(
                    f"MISMATCH [{tag}] pass {p} vec {i}: "
                    f"got (cls={cls}, top2=({best},{second})) "
                    f"exp (cls={exp_cls}, top2=({exp_best},{exp_second}))"
                )

    if not t_tot_list:
        print(f"RESULT [{tag}]: {ok}/{total} passed (no valid timings)")
        return None

    mean_comp = float(np.mean(t_comp_list))
    mean_tot = float(np.mean(t_tot_list))
    mean_rtt = float(np.mean(rtt_list))
    med_rtt = float(np.median(rtt_list))
    comp_us = mean_comp / CLK_HZ * 1e6
    tot_ms = mean_tot / CLK_HZ * 1e3
    comp_share = (mean_comp / mean_tot) * 100.0

    print(
        f"RESULT [{tag}]: {ok}/{total} bit-exact | "
        f"t_compute={mean_comp:.1f} cyc ({comp_us:.2f} us) | "
        f"t_total={mean_tot:.1f} cyc ({tot_ms:.3f} ms) | "
        f"compute={comp_share:.3f}% | "
        f"PC RTT mean={mean_rtt:.2f} ms (med={med_rtt:.2f} ms)"
    )
    return {
        "ok": ok,
        "total": total,
        "t_comp": mean_comp,
        "t_tot": mean_tot,
        "tot_ms": tot_ms,
        "rtt_mean": mean_rtt,
        "rtt_med": med_rtt,
    }


def test_timeout_and_switchback(ser, inputs, exp_counts_all, exp_preds):
    print("\n--- Timeout recovery & mode switch-back ---")
    tile0 = inputs[0].reshape(24, 16)
    exp_cnt0 = exp_counts_all[0].astype(np.uint8)
    exp_cls0 = int(exp_preds[0])

    # Send truncated packed frame, wait > 100 us (2 ms), then send valid packed frame
    ser.write(bytes([HDR_PACKED]) + b"\xA5" * 10)
    ser.flush()
    time.sleep(0.002)
    ser.reset_input_buffer()
    cls, _, _, counts, _, t_tot_p, _ = send_and_recv(ser, tile0, packed=True)
    assert cls == exp_cls0 and np.array_equal(counts, exp_cnt0), "Packed recovery mismatch"
    print(f"PASS packed timeout recovery (t_total={t_tot_p} cyc)")

    # Immediately switch back from packed (0xAB) to raw (0xAA)
    cls, _, _, counts, _, t_tot_r, _ = send_and_recv(ser, tile0, packed=False)
    assert cls == exp_cls0 and np.array_equal(counts, exp_cnt0), "Raw switch-back mismatch"
    print(f"PASS packed -> raw switch-back (t_total={t_tot_r} cyc)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("golden_npz", help="Path to golden_vectors.npz")
    ap.add_argument("port", nargs="?", default="/dev/ttyUSB1")
    ap.add_argument("passes", nargs="?", type=int, default=5)
    ap.add_argument("--mode", choices=["both", "packed", "raw"], default="both")
    ap.add_argument("--baud", type=int, default=BAUD)
    args = ap.parse_args()

    data = np.load(args.golden_npz)
    inputs = data["input_u8"]
    exp_counts = data["popcounts"]
    exp_preds = data["preds"]

    with serial.Serial(
        port=args.port,
        baudrate=args.baud,
        timeout=0.5,
        exclusive=True,
    ) as ser:
        time.sleep(0.05)
        ser.reset_input_buffer()
        ser.reset_output_buffer()

        res_raw = res_packed = None
        if args.mode in ("both", "raw"):
            res_raw = run_benchmark(ser, inputs, exp_counts, exp_preds, args.passes, packed=False)
        if args.mode in ("both", "packed"):
            res_packed = run_benchmark(ser, inputs, exp_counts, exp_preds, args.passes, packed=True)
        if args.mode == "both":
            test_timeout_and_switchback(ser, inputs, exp_counts, exp_preds)

    if res_raw and res_packed:
        fpga_speedup = res_raw["t_tot"] / res_packed["t_tot"]
        rtt_speedup = res_raw["rtt_mean"] / res_packed["rtt_mean"]
        print("\n=== Summary ===")
        print(f"FPGA t_total speedup : {fpga_speedup:.2f}x ({res_raw['tot_ms']:.3f} ms -> {res_packed['tot_ms']:.3f} ms)")
        print(f"PC RTT speedup       : {rtt_speedup:.2f}x ({res_raw['rtt_mean']:.2f} ms -> {res_packed['rtt_mean']:.2f} ms)")


if __name__ == "__main__":
    main()
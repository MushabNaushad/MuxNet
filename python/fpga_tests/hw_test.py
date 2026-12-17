"""
hw_test.py  -  run the golden vectors on the Tang Nano 20K over UART

Usage:  python3 hw_test.py golden_vectors.npz [/dev/ttyUSB1] [passes]
Frame:  0xAA + 384 pixels  ->  reply 48 bytes:
        0x55, class, best, second, counts[36], t_compute (u32 LE), t_total (u32 LE)
"""
import sys, time, struct
import numpy as np
import serial

NPZ    = sys.argv[1] if len(sys.argv) > 1 else "golden_vectors.npz"
PORT   = sys.argv[2] if len(sys.argv) > 2 else "/dev/ttyUSB1"
PASSES = int(sys.argv[3]) if len(sys.argv) > 3 else 5
BAUD   = 1_000_000
FCLK   = 27e6

d = np.load(NPZ)
pix, pop, pred, lab = d["input_u8"][:, 0], d["popcounts"], d["preds"], d["true_labels"]
N = len(pix)
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def top2(c):
    b = s = 0
    for v in c:
        if v > b: s, b = b, v
        elif v > s: s = v
    return b, s


def run_frame(ser, v):
    frame = bytes([0xAA]) + pix[v].astype(np.uint8).tobytes()    # raster order y, x
    ser.reset_input_buffer()
    t0 = time.perf_counter()
    ser.write(frame)
    r = ser.read(48)
    dt = time.perf_counter() - t0
    return r, dt


def check(v, r):
    errs = []
    if len(r) != 48:
        return [f"only {len(r)} bytes"], None
    hdr, cls, best, second = r[0], r[1], r[2], r[3]
    counts = list(r[4:40])
    t_comp, t_tot = struct.unpack("<II", r[40:48])
    eb, es = top2(pop[v])
    if hdr != 0x55:                  errs.append(f"header {hdr:#x}")
    if cls != pred[v]:               errs.append(f"class {cls} exp {pred[v]}")
    if (best, second) != (eb, es):   errs.append(f"top2 {best},{second} exp {eb},{es}")
    bad = [k for k in range(36) if counts[k] != pop[v][k]]
    if bad:                          errs.append(f"{len(bad)} counts wrong, e.g. class {bad[0]}: "
                                                 f"{counts[bad[0]]} exp {pop[v][bad[0]]}")
    return errs, (cls, best, second, t_comp, t_tot)


ser = serial.Serial(PORT, BAUD, timeout=0.5, exclusive=True)
time.sleep(0.1)

# ---------------- test 1: golden vectors, several passes ----------------
print(f"port {PORT} @ {BAUD} baud, {N} vectors x {PASSES} passes\n")
ok = total = correct = 0
rtts, tcs, tts = [], [], []
for p in range(PASSES):
    for v in range(N):
        r, dt = run_frame(ser, v)
        errs, res = check(v, r)
        total += 1
        if not errs:
            ok += 1
            cls, best, second, tc, tt = res
            correct += int(cls == lab[v])
            rtts.append(dt); tcs.append(tc); tts.append(tt)
            if p == 0:
                print(f"vec {v:2d}: '{CLASSES[cls]}' (true '{CLASSES[lab[v]]}')  best {best:2d}  "
                      f"second {second:2d}  t_compute {tc} cyc  t_total {tt} cyc  rtt {dt*1e3:.2f} ms  OK")
        else:
            print(f"pass {p} vec {v:2d}: FAIL  " + "; ".join(errs))

# ---------------- test 2: broken frame, then a good one ----------------
ser.reset_input_buffer()
ser.write(bytes([0xAA]) + pix[0][:4].astype(np.uint8).tobytes())   # header + 64 pixels only
ser.flush()
time.sleep(0.01)                                                     # >> 100 us timeout
stray = ser.read(48)
r, _ = run_frame(ser, 1)
errs2, _ = check(1, r)
t2 = (len(stray) == 0) and not errs2
print(f"\ntimeout recovery: {'OK' if t2 else 'FAIL'}"
      + (f" (stray reply {len(stray)} bytes)" if stray else "")
      + (f" ({'; '.join(errs2)})" if errs2 else ""))

ser.close()

# ---------------- summary ----------------
print(f"\nframes bit-exact: {ok} / {total}")
print(f"accuracy vs true labels: {correct} / {ok}")
if tcs:
    print(f"t_compute: {np.mean(tcs):.0f} cycles = {np.mean(tcs)/FCLK*1e6:.2f} us  (FPGA, last pixel -> result)")
    print(f"t_total  : {np.mean(tts):.0f} cycles = {np.mean(tts)/FCLK*1e3:.3f} ms  (FPGA, header -> result)")
    print(f"PC round trip: mean {np.mean(rtts)*1e3:.2f} ms, min {np.min(rtts)*1e3:.2f}, "
          f"max {np.max(rtts)*1e3:.2f}  (incl. USB bridge + OS)")
    print(f"compute share of t_total: {100*np.mean(tcs)/np.mean(tts):.3f} %")
print("\nPASS" if ok == total and t2 else "\nFAIL")
print(f"LEDs should now show class {pred[1]} = {pred[1]:06b} (LED on = 1)")
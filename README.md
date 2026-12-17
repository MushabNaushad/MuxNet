# MuxNet: a multiplier-less plate-character CNN on a Tang Nano 20K

A licence-plate character classifier built only from 4:1 multiplexers, running on a low-cost Gowin FPGA. It is bit-exact with its software model, uses no multipliers and no block RAM, and classifies a character 2.56 µs after its last pixel arrives.

| | Accuracy (1,820 val tiles) | Time per character |
|---|---|---|
| PaddleOCR (Ryzen 7 5800X, CPU) | 91.8 % | 92.9 ms |
| **MuxNet on FPGA** (raw / format-constrained) | 84.3 % / 88.4 % | **9.65 ms** host round trip, **0.96 ms** on-chip |
| **Hybrid** (FPGA if confident, else PaddleOCR) | **93.4 %** | 39 ms |

FPGA: 30 % of LUTs, 25 % of registers, 0 DSP, 0 BRAM, 32 MHz Fmax (27 MHz clock).

## How it works

This project replaces the licence-plate character recognition model running on a CPU (PaddleOCR) with a multiplier-less CNN deployed on a low-cost FPGA. The CNN is a multiplexer-based network: every neuron takes 2 bits as selection inputs and selects one of 4 learned fixed values. This 4:1 mux is chosen because of the structure of the FPGA's LUTs, so each neuron is exactly one LUT and no extra storage is needed for the weights.

Training uses a soft version of the multiplexer, where the data bits are taken as weights and the output is a weighted combination of the selection lines and the data bits. This gives a floating-point value and allows gradient descent. After training, each value is rounded to a bit and the network is generated as SystemVerilog. The last layer has 1,800 binary outputs, 50 votes per class; the votes are summed and the class with the highest count is the prediction.

On the board, the host sends each 16×24 greyscale character over UART. The convolutions stream over the pixels as they arrive, the dense layers settle in one clock, and a 36-cycle scan picks the class. The reply carries the class, all 36 vote counts and the FPGA's own timing counters. The best-minus-second vote margin works as a confidence score: at a margin of 11 or more the FPGA is 99.7 % correct.

```
camera ─▶ YOLO plate box ─▶ segmentation ─▶ 16×24 tiles ─UART 1 Mbaud─▶ Tang Nano 20K ─▶ 36 scores ─▶ format check / whitelist
                         (host: PC or Raspberry Pi)                        (mux-net)
```

Full technical documentation: [`docs/muxnet_doc.pdf`](docs/muxnet_doc.pdf).

## Repository layout

```
Model/      dataset loader, training, evaluation, export to muxnet_hw.npz, NumPy reference, golden vectors
rtl/        SystemVerilog: uart, framer + packer (CNN.sv), front end, back end, generated conv/fc banks
tb/         Verilator testbenches: UART, stage-by-stage model check, full chip over UART
py/         RTL generator, hex export, generated-file checker
host/       FPGA client, hardware tests, PaddleOCR comparison, phone camera + plate pipeline
docs/       technical documentation (PDF + LaTeX)
```

## Requirements

- **Board:** Sipeed Tang Nano 20K (GW2AR-LV18QN88C8/I7). Update the on-board BL616 debugger firmware first: older firmware drops UART bursts longer than about 64 bytes.
- **FPGA tools:** Gowin EDA (tested V1.9.12.03), [openFPGALoader](https://github.com/trabucayre/openFPGALoader).
- **Simulation:** Verilator 5.x.
- **Python 3.10+:** `numpy`, `opencv-python`, `pyserial`, `torch` (training), `ultralytics` (plate detection), `paddleocr` (comparison only).

## Quick start (board already programmed)

```bash
# program the bitstream into SRAM
openFPGALoader -b tangnano20k impl/pnr/CNN.fs

# check the board against the golden vectors (raw and 2-bit packed frames)
python hw_test_packed.py golden_vectors.npz /dev/ttyUSB1 5

# accuracy on every validation tile, plus a bit-exact check against NumPy
python hw_dataset_test.py Model/Tiles val /dev/ttyUSB1 muxnet_hw.npz

# live demo from a phone camera (IP Webcam app)
python plate_segment.py http://<user>:<pass>@<phone-ip>:8080/video --port /dev/ttyUSB1
```

## Full flow

```bash
# 1. train and export (Model/)
python <train script>             # -> checkpoint
python <export script>            # -> muxnet_hw.npz, golden_vectors.npz

# 2. generate RTL and test vectors
python py/cnn_gen.py              # -> rtl/CNN/rtl/conv1.sv … fc3.sv
python py/export_hex.py golden_vectors.npz rtl/CNN/hex/
python py/check_conv_sv.py conv1 rtl/CNN/rtl/conv1.sv golden_vectors.npz   # also conv2, fc1..fc3

# 3. simulate
make sim DESIGN=cnn               # front + back end vs golden vectors, 11 internal checks
make sim DESIGN=CNN               # full chip over real UART bits

# 4. synthesise in Gowin EDA (top module CNN, SystemVerilog 2017), then program
openFPGALoader -b tangnano20k impl/pnr/CNN.fs

# 5. compare with PaddleOCR
python compare_chars_paddle_vs_fpga.py --source tiles --split val --max-per-source 0 --port /dev/ttyUSB1
```

## UART protocol (1 Mbaud, 8N1)

| Direction | Bytes | Content |
|---|---|---|
| host → FPGA, raw | 1 + 384 | `0xAA`, then pixels row by row |
| host → FPGA, packed | 1 + 96 | `0xAB`, then 4 pixels per byte: `p0 \| p1<<2 \| p2<<4 \| p3<<6`, `p = pixel >> 6` |
| FPGA → host | 48 | `0x55`, class, best, second, 36 counts, `t_compute` (u32 LE), `t_total` (u32 LE) |

Packing is lossless: the thermometer thresholds (64, 128, 192) only look at the top two bits of a pixel. A frame with a gap longer than 100 µs is discarded.

Pins: clock 27 MHz on pin 4, UART RX 70, TX 69 (through the on-board USB bridge), LEDs 15–20 (active low, show the predicted class).

## Author

Mushab Naushad, Department of Electronic and Telecommunication Engineering, University of Moratuwa. Independent personal project, 2026.

# MuxNet: a multiplier-less plate-character CNN on a Tang Nano 20K

A licence-plate character classifier built only from 4:1 multiplexers, running on a low-cost Gowin FPGA. It uses no multipliers and no block RAM, gives exactly the same results as its software model, and classifies a character 2.56 µs after its last pixel arrives.

It replaces the PaddleOCR character-recognition step of a Raspberry Pi gate system (YOLO plate detection → segmentation → character recognition → whitelist).

The full technical report is in [`docs/`](docs/).

## Key results

All numbers are on the same 1,820 validation tiles.

| | Accuracy | Time per character |
|---|---|---|
| PaddleOCR 3.7.0 (Ryzen 7 5800X, CPU) | 91.8 % | 92.9 ms |
| **MuxNet on the FPGA** | **86.8 %** raw, **90.9 %** with the plate format | **6.74 ms** host round trip, **0.96 ms** on-chip, **2.56 µs** compute |
| Hybrid (FPGA if its vote margin is ≥ 6, otherwise PaddleOCR) | 92.8 % raw, 93.5 % with the plate format | about 30 ms |
| Float CNN on the same data (reference) | 95.6 % (97.0 % with the plate format) | – |

- **Bit-exact:** 1,820 / 1,820 tiles give the same 36 scores on the board as in the NumPy model.
- **FPGA use:** 33 % logic, 25 % registers, 0 DSP, 0 block RAM; Fmax 33.1 MHz with a 27 MHz clock; 127 mW (Gowin estimate).
- **Confidence:** a vote margin of 11 or more is 99.5 % correct.

## How it works

- **Neuron = 4:1 mux.** Each neuron takes 2 bits as selection inputs and picks one of 4 learned values, so it fits in one FPGA LUT and needs no weight memory.
- **Training.** A soft multiplexer (the expected value of the mux under sigmoid weights) allows gradient descent. After training, the values are rounded to bits and written out as SystemVerilog.
- **Input.** The 16×24 greyscale tile is thresholded at 64, 128 and 192 (3 binary channels). Only the top 2 bits of each pixel matter, so four pixels fit in one UART byte.
- **Network.**
  - Two convolution layers: 16 and 32 kernels, each a 15-mux tree over 16 window bits from 2 channels, with 2×2 OR pooling.
  - Four dense layers: 3,000, 3,000, 3,000 and 1,800 neurons.
  - Output: 1,800 binary votes, 50 per class for 36 classes. The class with the most votes wins.
- **Hardware.**
  - The convolution, pooling and window stages stream one pixel at a time as the data arrives.
  - The dense layers settle in one clock.
  - A 36-cycle scan finds the best and second-best class.
- **Pipeline:** camera → YOLO plate box → segmentation → 16×24 tiles → UART at 1 Mbaud → Tang Nano 20K → 36 scores → format check → whitelist.

## Repository layout

| Folder | Contents |
|---|---|
| `data/raw/`, `data/tiles/` | Downloaded datasets; 18,995 prepared tiles with a `labels.csv` per source |
| `python/data_prep/` | Cropping, polarity check and tile preparation (`prep.py`) |
| `python/training/` | Training and evaluation (`dataloader.py`), export and NumPy reference (`hardware_step.py`), float CNN (`float_cnn.py`) |
| `weights/` | `muxnet_hw_v2.npz` (current model), `muxnet_hw_v1.npz` (first model) |
| `artifacts/` | Checkpoints and golden vectors |
| `python/codegen/` | RTL generator (`verilog_writer.py`), hex export, generated-file checker |
| `rtl/v2/`, `rtl/v2/generated/` | Hand-written SystemVerilog; generated conv and dense layers (`rtl/v1/` for the first model) |
| `tb/`, `sim/hex v2/` | Verilator testbenches and golden-vector hex files |
| `gowin/` | Gowin project (`CNN.gprj`); `src/` holds the RTL copy and the `.cst` / `.sdc` constraints |
| `python/fpga_tests/` | Hardware tests and the PaddleOCR comparison |
| `python/pipeline/` | YOLO and segmentation pipeline with the FPGA client |
| `results/benchmarks/` | Measured results (per-tile CSVs and reports) |
| `docs/` | Technical report |

## Requirements

**Hardware**
- Sipeed Tang Nano 20K (GW2AR-LV18QN88C8/I7) and a USB-C data cable.
- Update the on-board BL616 debugger firmware first: older firmware drops UART bursts longer than about 64 bytes.
- A Linux PC or Raspberry Pi as the host.

**Software (versions used)**

| Tool | Version |
|---|---|
| Python | 3.12.3 |
| PyTorch | 2.15.0 |
| NumPy | 2.3.5 |
| OpenCV | 5.1.0 |
| pyserial | 3.5 |
| PaddleOCR | 3.7.0 (PaddlePaddle 3.3.1), comparison only |
| Ultralytics YOLO | 8.4.240, live demo only |
| Verilator | 5.046 |
| Gowin EDA | V1.9.12.03 (Linux) |
| openFPGALoader | 0.12.0 |

## Quick start (bitstream already built)

```bash
openFPGALoader -b tangnano20k gowin/impl/pnr/CNN.fs

# golden vectors on the board: expect 100/100 in raw and packed mode
python3 python/fpga_tests/hw_test_packed.py \
        "artifacts/golden vectors/golden_vectors.npz" /dev/ttyUSB1 5

# full validation set: expect 1,820/1,820 identical, 86.81 % raw, 90.88 % constrained
python3 python/fpga_tests/hw_dataset_test.py data/tiles val /dev/ttyUSB1 \
        weights/muxnet_hw_v2.npz

# live demo
python3 python/pipeline/plate_segment.py <camera stream URL>
```

## Full flow

| Step | Command | Expected |
|---|---|---|
| 1. Tiles | `python/data_prep/prep.py` on the three Kaggle datasets in `data/raw/` | 18,995 tiles: 17,175 train, 1,820 validation |
| 2. Train | `python3 python/training/dataloader.py` | about 90.5 % train, 86.8 % validation after 200 epochs |
| 2. Export | `python3 python/training/hardware_step.py` → `weights/muxnet_hw_v2.npz`, golden vectors | NumPy matches PyTorch on 1,820/1,820 tiles |
| 3. Generate | `python3 python/codegen/verilog_writer.py`, `export_hex.py`, `check_conv_sv.py` | every generated line passes |
| 4. Simulate | `make sim DESIGN=cnn` (layer by layer), `make sim DESIGN=CNN` (full chip over UART) | every layer matches; 43 PASS, 0 FAIL; `t_compute` = 69 cycles |
| 5. Build | copy `rtl/v2/` and `rtl/v2/generated/` into `gowin/src/`, build `gowin/CNN.gprj` (top `CNN`) | about 33 % logic, Fmax about 33 MHz, no negative slack |
| 6. Board | `hw_test_packed.py`, `hw_dataset_test.py`, `compare_chars_paddle_vs_fpga.py` | 100/100; 1,820/1,820 identical; PaddleOCR 91.8 % |

A retrained model will land close to, not exactly on, these accuracies. From the export step on, every check must match exactly for whichever model was exported.

## UART protocol (1 Mbaud, 8N1)

| Direction | Bytes | Content |
|---|---|---|
| Host → FPGA, raw | 1 + 384 | `0xAA`, then pixels row by row |
| Host → FPGA, packed | 1 + 96 | `0xAB`, then `p0 \| p1<<2 \| p2<<4 \| p3<<6` with `p = pixel >> 6` |
| FPGA → host | 48 | `0x55`, class, best, second, 36 counts, `t_compute` (u32 LE), `t_total` (u32 LE) |

- A frame with a gap longer than 100 µs between bytes is dropped.
- Pins: clock on pin 4 (27 MHz), UART RX 70, TX 69, LEDs 15–20 (active low, show the predicted class).

## Datasets

- [German licence plate characters](https://www.kaggle.com/datasets/mogensmeissner/german-license-plate-characters) (mogensmeissner)
- [Indonesian licence plate dataset](https://www.kaggle.com/datasets/juanthomaswijaya/indonesian-license-plate-dataset) (juanthomaswijaya)
- [Licence plate characters detection OCR](https://www.kaggle.com/datasets/francescopettini/license-plate-characters-detection-ocr) (francescopettini)

## Based on

- F. Petersen et al., *Deep Differentiable Logic Gate Networks*, NeurIPS 2022.
- F. Petersen et al., *Convolutional Differentiable Logic Gate Networks*, NeurIPS 2024.
- L. Rüttgers et al., *Light Differentiable Logic Gate Networks*, ICLR 2026.

## Author

Mushab Naushad, Department of Electronic and Telecommunication Engineering, University of Moratuwa. Independent personal project, 2026.

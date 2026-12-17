# Character Recognition Comparison: PaddleOCR vs. Tang Nano 20K Mux-Net

- **Dataset source:** `--source tiles` (1820 characters)
- **UART mode:** `PACKED 0xAB (96B)` on `/dev/ttyUSB1` @ `1000000` baud
- **PaddleOCR backend:** `v3_rec`

## Accuracy by Source

| Source | n | PaddleOCR | FPGA (Raw) | FPGA (Format-Constrained) |
| :--- | ---: | ---: | ---: | ---: |
| german | 304 | 93.42% | 99.01% | 99.67% |
| indonesian | 1332 | 90.77% | 82.21% | 87.01% |
| lpchars | 184 | 96.20% | 75.00% | 79.35% |
| **All** | **1820** | **91.76%** | **84.29%** | **88.35%** |

## Latency Summary (mean per character)

| Path / Stage | Mean Latency | Speedup vs. PaddleOCR |
| :--- | ---: | ---: |
| **Path A: PaddleOCR** | 92.90 ms | 1.00x |
| **Path C: FPGA Host UART RTT** | 9.65 ms | 9.63x |
| **Path C: FPGA On-Chip (`t_total`)** | 0.963 ms | 96.5x |
| **Path C: FPGA Compute (`t_compute`)** | 2.56 us | 36,289x |

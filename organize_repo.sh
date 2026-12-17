#!/usr/bin/env bash
set -euo pipefail

# Preview first:  DRY_RUN=1 bash organize_repo.sh
# Execute:        bash organize_repo.sh
DRY_RUN="${DRY_RUN:-0}"

run() {
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[DRY-RUN] $*"
    else
        "$@"
    fi
}

safe_mv() {
    local src="$1" dst="$2"
    if [[ -e "$src" ]]; then
        run mv -n "$src" "$dst"
    fi
}

safe_cp() {
    local src="$1" dst="$2"
    if [[ -e "$src" ]]; then
        run cp -n "$src" "$dst"
    fi
}

echo "=== 1. Creating folders ==="
run mkdir -p \
    rtl/generated \
    rtl/archive \
    tb \
    sim \
    python/training \
    python/codegen \
    python/data_prep \
    python/fpga_tests \
    python/pipeline \
    weights \
    results/benchmarks \
    artifacts/checkpoints \
    data

echo "=== 2. Organizing RTL & testbenches ==="
# Generated LUT layers from Version 2
for f in conv1.sv conv2.sv fc1.sv fc2.sv fc3.sv; do
    safe_mv "Model/rtl/Version 2/$f" "rtl/generated/$f"
done

# Hand-written RTL from Version 2
for f in "Model/rtl/Version 2"/*.sv; do
    [[ -e "$f" ]] && safe_mv "$f" "rtl/"
done

# Keep Version 1 CNN.sv (raw-only) in rtl/archive and stash rest of Version 1 locally
safe_cp "Model/rtl/Version 1/CNN.sv" "rtl/archive/CNN_v1_raw_only.sv"
safe_mv "Model/rtl/Version 1" "artifacts/rtl_v1_archive"

# Testbenches
for f in Model/rtl/tbs/*.sv; do
    [[ -e "$f" ]] && safe_mv "$f" "tb/"
done

echo "=== 3. Organizing Python scripts ==="
# Training
safe_mv "Model/dataloader.py" "python/training/dataloader.py"
safe_mv "scripts/training/dataloader.py" "python/training/dataloader_v1_archive.py"
for f in hardware_step.py qAct.py rem.py; do
    safe_mv "Model/$f" "python/training/$f"
done

# Codegen & verification
for f in verilog_writer.py export_hex.py check_conv_sv.py; do
    safe_mv "Model/$f" "python/codegen/$f"
done

# Data prep
for f in scripts/data_prep/*.py; do
    [[ -e "$f" ]] && safe_mv "$f" "python/data_prep/"
done
safe_mv "Model/Tiles/cleanup.py" "python/data_prep/cleanup_tiles.py"
safe_mv "Model/invert/invert.py" "python/data_prep/invert_model.py"

# FPGA tests & benchmarks
safe_mv "Hardware/tests/echo_test.py" "python/fpga_tests/echo_test.py"
for f in hw_test.py hw_test_packed.py hw_dataset_test.py; do
    safe_mv "Model/$f" "python/fpga_tests/$f"
done
safe_mv "compare_chars_paddle_vs_fpga.py" "python/fpga_tests/compare_chars_paddle_vs_fpga.py"

# Camera / plate pipeline
for f in phone_cam.py plate_segment.py; do
    safe_mv "Model/$f" "python/pipeline/$f"
done

echo "=== 4. Organizing weights, results, checkpoints, and local dumps ==="
# Tracked weight export
safe_mv "Model/muxnet_hw.npz" "weights/muxnet_hw.npz"

# Tracked benchmark results
safe_mv "char_comparison.csv" "results/benchmarks/char_comparison.csv"
safe_mv "char_comparison_report.md" "results/benchmarks/char_comparison_report.md"
safe_mv "Model/hw_results_val.csv" "results/benchmarks/hw_results_val.csv"
safe_mv "Model/hw_results_test.csv" "results/benchmarks/hw_results_test.csv"
safe_mv "artifacts/class_counts.csv" "results/benchmarks/class_counts.csv"

# Local-only checkpoints, golden vectors, and error dumps (gitignored)
safe_mv "Model/golden_vectors.npz" "artifacts/golden_vectors.npz"
safe_mv "artifacts/muxnet_final_pre_sl.pt" "artifacts/checkpoints/muxnet_final_pre_sl.pt"
for f in Model/*.pt; do
    [[ -e "$f" ]] && safe_mv "$f" "artifacts/checkpoints/"
done
safe_mv "Model/misclassified_raw" "artifacts/misclassified_raw"
safe_mv "Model/misclassified_constrained" "artifacts/misclassified_constrained"
safe_mv "Model/quarantine_train" "artifacts/quarantine_train"

# Local-only tiles & sim hex (gitignored)
safe_mv "Model/Tiles" "data/tiles"
safe_mv "Model/hex" "sim/hex"

echo "=== 5. Writing .gitignore ==="
if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN] write .gitignore"
else
cat << 'EOF' > .gitignore
# --- Virtual environments & Python ---
.venv/
venv/
env/
**/.venv/
__pycache__/
*.py[cod]
*$py.class
.pytest_cache/
.ipynb_checkpoints/

# --- Datasets & raw archives ---
data/
Dataset/
*.zip
*.tar
*.tar.gz
*.7z
*.mat
*.npy

# --- Model checkpoints, golden vectors & error dumps ---
artifacts/
*.pt
*.pth
*.onnx
*.npz
!weights/muxnet_hw.npz

# --- Simulation & Verilator ---
obj_dir/
sim/hex/
*.vcd
*.fst
*.ghw
sim_build/

# --- Gowin EDA build artifacts ---
impl/
*.fs
*.bin
*.binx
*.db
*.vg
*.vo
*.sdf
*.gprj.user
*.log
cmd.do

# --- LaTeX / report build artifacts ---
*.aux
*.bbl
*.blg
*.fdb_latexmk
*.fls
*.lof
*.lot
*.out
*.synctex.gz
*.toc

# --- OS & IDE ---
.DS_Store
Thumbs.db
.vscode/
.idea/
*.swp
*~
EOF
fi

echo ""
echo "Done! Verify before committing:"
echo "  1. Remove now-empty old folders if desired: find Model Hardware scripts -type d -empty"
echo "  2. Preview tracked files & largest sizes:"
echo "       git init && git add . && git ls-files -z | xargs -0 du -h | sort -rh | head -n 20"

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from dataloader import MuxNet, CharDataset, DataLoader
from pathlib import Path



def export_muxnet_npz(model, out_path="muxnet_hw.npz", classes="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
    model.eval()
    conv1, conv2 = model.features[0], model.features[2]
    fc1, fc2, fc3, fc4 = model.classifier[1], model.classifier[2], model.classifier[3], model.classifier[4]
    group_sum = model.classifier[5]

    conventions = (
        "thresholds: uint8 >= [64, 128, 192] (matches float32/255 > [0.25, 0.5, 0.75]); "
        "mux_lut_index: (a << 1) | b = 2*a + b -> [d0, d1, d2, d3]; "
        "conv_window_index: c*9 + ky*3 + kx (zero-padded 3x3); "
        "conv_tree: 16 inputs, 15 muxes; rows 0..7 on input pairs (2j, 2j+1), rows 8..11 on those outputs, rows 12..13, row 14 last; "
        "pool2d: 2x2 bitwise OR; "
        "flatten_index: c*24 + y*4 + x from (32, 6, 4) -> 768; "
        "scores: popcount over group_size=50 equals logits * tau (tau=4); "
        "tie_break: lowest class index (0..35) wins."
    )

    np.savez(
        out_path,
        # Quantization & readout parameters
        thresholds=np.array([64, 128, 192], dtype=np.uint8),
        group_size=np.int32(group_sum.group_size),
        tau=np.int32(group_sum.tau),
        classes=np.array(list(classes)),
        conventions=np.array(conventions),

        # Conv1: indices (16, 16) in [0..26], luts (16, 15, 4) in {0, 1}
        conv1_indices=conv1.indices.detach().cpu().numpy().astype(np.int32),
        conv1_luts=(conv1.theta.detach().cpu().numpy() > 0).astype(np.uint8),

        # Conv2: indices (32, 16) in [0..143], luts (32, 15, 4) in {0, 1}
        conv2_indices=conv2.indices.detach().cpu().numpy().astype(np.int32),
        conv2_luts=(conv2.theta.detach().cpu().numpy() > 0).astype(np.uint8),

        # Dense layers: indices (out, 2), luts (out, 4) in {0, 1}
        fc1_indices=fc1.indices.detach().cpu().numpy().astype(np.int32),
        fc1_luts=(fc1.theta.detach().cpu().numpy() > 0).astype(np.uint8),

        fc2_indices=fc2.indices.detach().cpu().numpy().astype(np.int32),
        fc2_luts=(fc2.theta.detach().cpu().numpy() > 0).astype(np.uint8),

        fc3_indices=fc3.indices.detach().cpu().numpy().astype(np.int32),
        fc3_luts=(fc3.theta.detach().cpu().numpy() > 0).astype(np.uint8),

        fc4_indices=fc4.indices.detach().cpu().numpy().astype(np.int32),
        fc4_luts=(fc4.theta.detach().cpu().numpy() > 0).astype(np.uint8),
    )

def np_mux_dense(x_u8, indices, luts):
    """
    x_u8:    (B, in_features) uint8 in {0, 1}
    indices: (out_features, 2) int32
    luts:    (out_features, 4) uint8 in {0, 1}
    """
    a = x_u8[:, indices[:, 0]]          # (B, out_features)
    b = x_u8[:, indices[:, 1]]          # (B, out_features)
    sel = (a << 1) | b                  # 2*a + b in {0, 1, 2, 3}
    return np.take_along_axis(luts[None, :, :], sel[:, :, None], axis=-1).squeeze(-1)

def np_mux_conv(x_u8, indices, luts):
    """
    x_u8:    (B, C, H, W) uint8 in {0, 1}
    indices: (out_c, 16) int32 in [0 .. C*9 - 1]
    luts:    (out_c, 15, 4) uint8 in {0, 1}
    """
    B, C, H, W = x_u8.shape
    padded = np.pad(x_u8, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0)

    # sliding_window_view gives (B, C, H, W, 3, 3); reorder to (B, H, W, C, 3, 3) -> c*9 + ky*3 + kx
    patches = sliding_window_view(padded, (3, 3), axis=(-2, -1))
    patches = patches.transpose(0, 2, 3, 1, 4, 5).reshape(B, H, W, C * 9)

    bits = patches[:, :, :, indices]  # (B, H, W, out_c, 16)

    def eval_stage(inp, stage_luts):
        sel = (inp[..., 0::2] << 1) | inp[..., 1::2]
        return np.take_along_axis(
            stage_luts[None, None, None, :, :, :],
            sel[..., None],
            axis=-1,
        ).squeeze(-1)

    s1 = eval_stage(bits, luts[:, 0:8, :])    # 16 -> 8
    s2 = eval_stage(s1,   luts[:, 8:12, :])   # 8 -> 4
    s3 = eval_stage(s2,   luts[:, 12:14, :])  # 4 -> 2
    s4 = eval_stage(s3,   luts[:, 14:15, :])  # 2 -> 1
    return s4.squeeze(-1).transpose(0, 3, 1, 2)  # (B, out_c, H, W)

def save_golden_vectors(val_dataset, hw, run_path_b_fn, num_vectors=20, out_path="golden_vectors.npz"):
    # Pick evenly spaced indices across the validation set for broad class coverage
    sample_indices = np.linspace(0, len(val_dataset) - 1, num_vectors, dtype=int)

    raw_imgs = []
    labels = []
    for idx in sample_indices:
        img_t, lbl_t = val_dataset[idx]
        img_u8 = np.rint(img_t.numpy() * 255.0).astype(np.uint8)  # (1, 24, 16)
        raw_imgs.append(img_u8)
        labels.append(int(lbl_t.item()))

    batch_u8 = np.stack(raw_imgs, axis=0)  # (20, 1, 24, 16)
    traces = run_path_b_fn(batch_u8, hw)

    np.savez(
        out_path,
        sample_indices=sample_indices.astype(np.int32),
        true_labels=np.array(labels, dtype=np.int32),
        input_u8=batch_u8,                     # (20, 1, 24, 16) uint8
        therm=traces["therm"],                 # (20, 3, 24, 16) uint8 {0,1}
        conv1=traces["conv1"],                 # (20, 16, 24, 16) uint8 {0,1}
        pool1=traces["pool1"],                 # (20, 16, 12, 8) uint8 {0,1}
        conv2=traces["conv2"],                 # (20, 32, 12, 8) uint8 {0,1}
        pool2=traces["pool2"],                 # (20, 32, 6, 4) uint8 {0,1}
        flat=traces["flat"],                   # (20, 768) uint8 {0,1}
        fc1=traces["fc1"],                     # (20, 3000) uint8 {0,1}
        fc2=traces["fc2"],                     # (20, 3000) uint8 {0,1}
        fc3=traces["fc3"],                     # (20, 3000) uint8 {0,1}
        fc4=traces["fc4"],                     # (20, 1800) uint8 {0,1}
        popcounts=traces["popcounts"],         # (20, 36) int32 in [0..50]
        preds=traces["preds"].astype(np.int32) # (20,) int32 in [0..35]
    )

def np_maxpool2x2(x_u8):
    B, C, H, W = x_u8.shape
    return x_u8.reshape(B, C, H // 2, 2, W // 2, 2).max(axis=(3, 5))

@torch.no_grad()
def verify_path_b_parity(model, loader, hw):

    tau = int(hw["tau"])
    total_samples = 0
    popcount_matches = 0
    pred_matches = 0
    val_correct = 0
    # images_u8: (B, 1, 24, 16) uint8 -> therm: (B, 3, 24, 16) uint8
    for images, labels in loader:
        images_u8 = np.rint(images.cpu().numpy() * 255.0).astype(np.uint8)
        therm = (images_u8 >= hw["thresholds"].reshape(1, 3, 1, 1)).astype(np.uint8)
        conv1 = np_mux_conv(therm, hw["conv1_indices"], hw["conv1_luts"])
        pool1 = np_maxpool2x2(conv1)
        conv2 = np_mux_conv(pool1, hw["conv2_indices"], hw["conv2_luts"])
        pool2 = np_maxpool2x2(conv2)
        flat = pool2.reshape(pool2.shape[0], -1)  # (B, 768)
        dense1 = np_mux_dense(flat, hw["fc1_indices"], hw["fc1_luts"])
        dense2 = np_mux_dense(dense1, hw["fc2_indices"], hw["fc2_luts"])
        dense3 = np_mux_dense(dense2, hw["fc3_indices"], hw["fc3_luts"])
        dense4 = np_mux_dense(dense3, hw["fc4_indices"], hw["fc4_luts"])
        popcounts = dense4.reshape(dense4.shape[0], 36, int(hw["group_size"])).sum(axis=-1, dtype=np.int32)
        preds = np.argmax(popcounts, axis=1)  # Lowest index wins ties

        pt_logits = model(images.to(device)).cpu().numpy()
        pt_popcounts = np.rint(pt_logits * tau).astype(np.int32)
        pt_preds = np.argmax(pt_logits, axis=1)

        B = labels.size(0)
        total_samples += B
        popcount_matches += int(np.all(popcounts == pt_popcounts, axis=1).sum())
        pred_matches += int((preds == pt_preds).sum())
        val_correct += int((preds == labels.numpy()).sum())

        # Stop early and print diagnostics if any single score disagrees
        if not np.array_equal(popcounts, pt_popcounts):
            bad_i = int(np.where(np.any(popcounts != pt_popcounts, axis=1))[0][0])
            print(f"Mismatch at sample {total_samples - B + bad_i}:")
            print("  Path B popcounts :", popcounts[bad_i])
            print("  PyTorch logits*4 :", pt_popcounts[bad_i])
            break

    print(f"Samples verified     : {total_samples}")
    print(f"Popcount exact match : {popcount_matches}/{total_samples} ({popcount_matches / total_samples:.2%})")
    print(f"Prediction match     : {pred_matches}/{total_samples} ({pred_matches / total_samples:.2%})")
    print(f"Path B Val Accuracy  : {val_correct}/{total_samples} ({val_correct / total_samples:.2%})")

    assert popcount_matches == total_samples, "Popcount mismatch between Path B and PyTorch!"
    assert pred_matches == total_samples, "Prediction mismatch between Path B and PyTorch!"

def run_path_b(images_u8, hw):
    """
    Runs the pure-NumPy hardware forward pass on uint8 images (B, 1, 24, 16)
    and returns every intermediate layer output for parity checks or Verilog testbenches.
    """
    therm = (images_u8 >= hw["thresholds"].reshape(1, 3, 1, 1)).astype(np.uint8)
    conv1 = np_mux_conv(therm, hw["conv1_indices"], hw["conv1_luts"])
    pool1 = np_maxpool2x2(conv1)
    conv2 = np_mux_conv(pool1, hw["conv2_indices"], hw["conv2_luts"])
    pool2 = np_maxpool2x2(conv2)
    flat = pool2.reshape(pool2.shape[0], -1)

    fc1 = np_mux_dense(flat, hw["fc1_indices"], hw["fc1_luts"])
    fc2 = np_mux_dense(fc1, hw["fc2_indices"], hw["fc2_luts"])
    fc3 = np_mux_dense(fc2, hw["fc3_indices"], hw["fc3_luts"])
    fc4 = np_mux_dense(fc3, hw["fc4_indices"], hw["fc4_luts"])

    popcounts = fc4.reshape(fc4.shape[0], 36, int(hw["group_size"])).sum(axis=-1, dtype=np.int32)
    preds = np.argmax(popcounts, axis=1).astype(np.int32)

    return {
        "therm": therm,           # (B, 3, 24, 16) uint8 {0, 1}
        "conv1": conv1,           # (B, 16, 24, 16) uint8 {0, 1}
        "pool1": pool1,           # (B, 16, 12, 8) uint8 {0, 1}
        "conv2": conv2,           # (B, 32, 12, 8) uint8 {0, 1}
        "pool2": pool2,           # (B, 32, 6, 4) uint8 {0, 1}
        "flat": flat,             # (B, 768) uint8 {0, 1}
        "fc1": fc1,               # (B, 3000) uint8 {0, 1}
        "fc2": fc2,               # (B, 3000) uint8 {0, 1}
        "fc3": fc3,               # (B, 3000) uint8 {0, 1}
        "fc4": fc4,               # (B, 1800) uint8 {0, 1}
        "popcounts": popcounts,   # (B, 36) int32 [0..50]
        "preds": preds,           # (B,) int32 [0..35]
    }


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MuxNet()
model.to(device)
state = torch.load("best_muxnet_91%.pt", map_location=device, weights_only=True)
model.load_state_dict(state)
model.eval()

export_muxnet_npz(model, out_path="muxnet_hw.npz")

ROOT = Path(__file__).resolve().parents[2]
val_dataset = CharDataset(ROOT / "data" / "tiles", split="val", augment=False)
val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

hw = np.load("muxnet_hw.npz")
verify_path_b_parity(model, val_loader, hw)
save_golden_vectors(val_dataset, hw, run_path_b, num_vectors=20, out_path="golden_vectors.npz")
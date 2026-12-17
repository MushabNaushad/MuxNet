import pandas as pd
import cv2
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
from torchvision.transforms import RandomAffine, InterpolationMode
import torch.nn.functional as F

CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

class CharDataset(Dataset):
    def __init__(self, data_dir, split, root_dir="", augment=False):
        df = pd.read_csv(f"{data_dir}/labels.csv")

        self.df = df[df["split"] == split].reset_index(drop=True)
        self.root_dir = Path(root_dir)
        self.augment = augment
        self.transform = self.get_transform((-5, 5), (0.06, 0.06), (0.9, 1.1), (-5, 5))


    def __len__(self):
        return len(self.df)

    def get_transform(self, degrees, translate, scale, shear):
        return RandomAffine(
            degrees=degrees,
            translate=translate,
            scale=scale,
            shear=shear,
            interpolation=InterpolationMode.BILINEAR,
            fill=0,
        )

    def get_sampler(self):
        if "weight" in self.df.columns:
            sample_weights = self.df["weight"].values
        else:
            counts = self.df["label"].astype(str).value_counts()
            class_weights = 1.0 / counts
            sample_weights = self.df["label"].astype(str).map(class_weights).values

        return WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.root_dir / str(row["file"])

        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        gray = gray.astype(np.float32) / 255.0
        img_1ch = np.expand_dims(gray, axis=0)
        label = CLASSES.index(str(row["label"]))

        img = torch.from_numpy(img_1ch)              
        if self.augment:
            img = self.transform(img)               
        return img, torch.tensor(label, dtype=torch.long)

class ThermThresh(torch.nn.Module):
    def __init__(self):  
        super().__init__()
        self.register_buffer("thresholds", torch.tensor([0.25, 0.5, 0.75]).view(1, 3, 1, 1))

    def forward(self, x):
        return (x > self.thresholds).float()


def softMux(a, b, d0, d1, d2, d3):
    return (1-a)*(1-b)*d0 + (1-a)*b*d1 + a*(1-b)*d2 + a*b*d3

class MuxConv(torch.nn.Module):
    def __init__(self, in_channels=3, out_channels=16, kernel_size=3, seed=42):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

        total_candidates = in_channels * kernel_size * kernel_size  
        g = torch.Generator().manual_seed(seed)

        indices = torch.stack([
            torch.randperm(total_candidates, generator=g)[:8]
            for _ in range(out_channels)
        ])

        self.register_buffer("indices", indices)
        init = torch.tensor([-2.0, -2.0, 2.0, 2.0]).expand(out_channels, 7, 4)
        self.theta = torch.nn.Parameter(init + 0.5 * torch.randn(out_channels, 7, 4, generator=g))

    def forward(self, x):
        B, _, H, W = x.shape
        patches = F.unfold(x, kernel_size=self.kernel_size, padding=self.padding)
        bits = patches[:, self.indices, :].view(B, self.theta.size(0), 8, H, W)

        d = torch.sigmoid(self.theta) if self.training else (self.theta > 0).float()
        d = d.view(1, -1, 7, 1, 1, 4)

        d1 = d[:, :, 0:4]
        s1 = softMux(
            bits[:, :, 0::2], bits[:, :, 1::2],
            d1[..., 0], d1[..., 1], d1[..., 2], d1[..., 3],
        )

        d2 = d[:, :, 4:6]
        s2 = softMux(
            s1[:, :, 0::2], s1[:, :, 1::2],
            d2[..., 0], d2[..., 1], d2[..., 2], d2[..., 3],
        )

        d3 = d[:, :, 6:7]
        out = softMux(
            s2[:, :, 0:1], s2[:, :, 1:2],
            d3[..., 0], d3[..., 1], d3[..., 2], d3[..., 3],
        )

        return out.squeeze(2)  

class MuxDense(torch.nn.Module):
    def __init__(self, in_features, out_features, seed=42):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        g = torch.Generator().manual_seed(seed)
        total_wires = 2 * out_features
        num_perms = (total_wires + in_features - 1) // in_features
        perms = [torch.randperm(in_features, generator=g) for _ in range(num_perms)]
        indices = torch.cat(perms)[:total_wires].view(out_features, 2)

        self.register_buffer("indices", indices)

        init = torch.tensor([-2.0, -2.0, 2.0, 2.0]).expand(out_features, 4)
        self.theta = torch.nn.Parameter(init + 0.5 * torch.randn(out_features, 4, generator=g))

    def forward(self, x):
        pairs = x[:, self.indices]
        a, b = pairs[:, :, 0], pairs[:, :, 1]

        d = torch.sigmoid(self.theta) if self.training else (self.theta > 0).float()
        return softMux(a, b, d[:, 0], d[:, 1], d[:, 2], d[:, 3])

class GroupSum(torch.nn.Module):
    def __init__(self, k=36, group_size=50, tau=1.0):
        super().__init__()
        self.k = k
        self.group_size = group_size
        self.tau = tau

    def forward(self, x):
        return x.view(x.size(0), self.k, self.group_size).sum(dim=-1) / self.tau


class MuxNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.thresh = ThermThresh()
        self.features = torch.nn.Sequential(
            MuxConv(3, 16, 3, 1),
            torch.nn.MaxPool2d(2),

            MuxConv(16, 32, 3, 2),
            torch.nn.MaxPool2d(2)
        )

        self.classifier = torch.nn.Sequential(
            torch.nn.Flatten(),
            MuxDense(768, 3000, 1),
            MuxDense(3000, 3000, 2),
            MuxDense(3000, 1800, 3),
            GroupSum(36, 50, 4)
        )
    
    def forward(self, x):
        x = self.thresh(x)       # (B, 1, 24, 16) -> (B, 3, 24, 16)
        x = self.features(x)     # -> (B, 32, 6, 4)
        return self.classifier(x)
        
train_dataset = CharDataset("german", split="train", root_dir="german", augment=True)
val_dataset = CharDataset(
    "german",
    split="val",
    root_dir="german",
)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,                      
    sampler=train_dataset.get_sampler(),
    num_workers=4,                          
    pin_memory=True,                        
)

val_loader = DataLoader(
    val_dataset,
    batch_size=256,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MuxNet()
model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=2e-2)
criterion = torch.nn.CrossEntropyLoss()

epochs = 600
best_val_acc = 0.0

for epoch in range(1, epochs + 1):
    # --- 1. Full-dataset training (Soft MUX mode) ---
    model.train()
    total_loss = 0.0
    soft_correct = 0
    total_train = 0

    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        soft_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_train += batch_size

    train_loss = total_loss / total_train
    train_soft_acc = soft_correct / total_train

    # --- 2. Full-dataset validation (Hard binary MUX mode) ---
    if epoch % 10 == 0 or epoch == 1:
        model.eval()
        val_loss_sum = 0.0
        hard_correct = 0
        total_val = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                logits = model(images)
                loss = criterion(logits, labels)

                batch_size = labels.size(0)
                val_loss_sum += loss.item() * batch_size
                hard_correct += (logits.argmax(dim=1) == labels).sum().item()
                total_val += batch_size

        val_loss = val_loss_sum / total_val
        val_hard_acc = hard_correct / total_val

        if val_hard_acc > best_val_acc:
            best_val_acc = val_hard_acc
            torch.save(model.state_dict(), "best_muxnet.pt")

        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"Train Loss: {train_loss:.4f}, Soft Acc: {train_soft_acc:.2%} | "
            f"Val Loss: {val_loss:.4f}, Hard Acc: {val_hard_acc:.2%}"
        )


@torch.no_grad()
def evaluate_per_class(model, loader, device, classes=CLASSES):
    model.eval()  # Hard binary (theta > 0) mode
    num_classes = len(classes)
    class_correct = torch.zeros(num_classes, dtype=torch.long)
    class_total = torch.zeros(num_classes, dtype=torch.long)

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        preds = model(images).argmax(dim=1)
        matches = preds == labels

        class_total += torch.bincount(labels.cpu(), minlength=num_classes)
        class_correct += torch.bincount(labels[matches].cpu(), minlength=num_classes)

    overall_acc = class_correct.sum().item() / class_total.sum().item()
    print(f"\nOverall Hard Accuracy: {overall_acc:.2%} ({class_correct.sum().item()}/{class_total.sum().item()})")
    print("-" * 74)

    # Display all 36 classes in 3 aligned columns (12 rows x 3 columns)
    rows = (num_classes + 2) // 3
    for r in range(rows):
        cells = []
        for c in range(3):
            idx = r + c * rows
            if idx < num_classes:
                ch = classes[idx]
                tot = class_total[idx].item()
                cor = class_correct[idx].item()
                acc_str = f"{cor / tot:6.1%}" if tot > 0 else "   N/A"
                cells.append(f" {ch}: {acc_str} ({cor:>3}/{tot:<3})")
        print(" |".join(cells))

    # Flag the 5 lowest-accuracy classes that have validation samples
    valid_mask = class_total > 0
    if valid_mask.any():
        accs = torch.where(valid_mask, class_correct.float() / class_total.float(), torch.tensor(2.0))
        worst_indices = torch.argsort(accs)[:5]
        print("-" * 74)
        worst_str = ", ".join(
            f"'{classes[i]}' ({class_correct[i]}/{class_total[i]} = {accs[i]:.1%})"
            for i in worst_indices if valid_mask[i]
        )
        print(f"Lowest accuracy classes: {worst_str}")
@torch.no_grad()
def print_top_confusions(model, loader, device, classes=CLASSES, top_k=15):
    model.eval()  # Evaluate hard binary (theta > 0) circuit
    num_classes = len(classes)
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long)

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        preds = model(images).argmax(dim=1).cpu()
        labels = labels.cpu()

        flat_indices = labels * num_classes + preds
        cm += torch.bincount(flat_indices, minlength=num_classes * num_classes).view(num_classes, num_classes)

    row_totals = cm.sum(dim=1)
    errors_only = cm.clone()
    errors_only.fill_diagonal_(0)

    total_samples = cm.sum().item()
    total_errors = errors_only.sum().item()

    if total_errors == 0:
        print(f"0 errors across {total_samples} samples (100.00% hard accuracy) — no confusions to report.")
        return

    counts, flat_idxs = torch.topk(errors_only.flatten(), k=min(top_k, num_classes * num_classes))

    print(f"\nTop {top_k} Confusions | Total Errors: {total_errors}/{total_samples} ({total_errors / total_samples:.2%} error rate)")
    print("-" * 68)
    print(f"{'Rank':<5} {'True':<6} {'Pred':<6} {'Count':>7} {'% of True Class':>17} {'% of All Errors':>17}")
    print("-" * 68)

    for rank, (cnt_tensor, flat_idx) in enumerate(zip(counts, flat_idxs), start=1):
        cnt = cnt_tensor.item()
        if cnt == 0:
            break
        true_idx, pred_idx = divmod(flat_idx.item(), num_classes)
        true_ch = classes[true_idx]
        pred_ch = classes[pred_idx]
        true_tot = row_totals[true_idx].item()

        pct_class = (cnt / true_tot) if true_tot > 0 else 0.0
        pct_errors = cnt / total_errors

        print(
            f"{rank:<5} '{true_ch}'    '{pred_ch}'    {cnt:>7} "
            f"{pct_class:>16.1%} {pct_errors:>16.1%}"
        )



model.load_state_dict(torch.load("best_muxnet.pt", map_location=device, weights_only=True))
evaluate_per_class(model, val_loader, device)
model.load_state_dict(torch.load("best_muxnet.pt", map_location=device, weights_only=True))
print_top_confusions(model, val_loader, device, top_k=15)
# Truth-table order: [d0 (00), d1 (01), d2 (10), d3 (11)]
GATE_TABLE = [
    (0,  "0000", "CONST 0", "Constant"),
    (1,  "0001", "AND",     "Gate"),
    (2,  "0010", "A & ~B",  "Gate"),
    (3,  "0011", "PASS A",  "Connection"),
    (4,  "0100", "~A & B",  "Gate"),
    (5,  "0101", "PASS B",  "Connection"),
    (6,  "0110", "XOR",     "Gate"),
    (7,  "0111", "OR",      "Gate"),
    (8,  "1000", "NOR",     "Gate"),
    (9,  "1001", "XNOR",    "Gate"),
    (10, "1010", "NOT B",   "Connection"),
    (11, "1011", "A | ~B",  "Gate"),
    (12, "1100", "NOT A",   "Connection"),
    (13, "1101", "~A | B",  "Gate"),
    (14, "1110", "NAND",    "Gate"),
    (15, "1111", "CONST 1", "Constant"),
]

CONN_IDS = [3, 5, 10, 12]
GATE_IDS = [1, 2, 4, 6, 7, 8, 9, 11, 13, 14]
CONST_IDS = [0, 15]


def _count_gates(theta_slice):
    bit_weights = torch.tensor([8, 4, 2, 1], dtype=torch.long)
    bits = (theta_slice.reshape(-1, 4) > 0).to(torch.long)
    gate_ids = (bits * bit_weights).sum(dim=1)
    return torch.bincount(gate_ids, minlength=16)


def _summarize_counts(counts):
    total = counts.sum().item()
    conn = counts[CONN_IDS].sum().item()
    gate = counts[GATE_IDS].sum().item()
    const = counts[CONST_IDS].sum().item()
    # Active input wires: 2 per Gate, 1 per Connection, 0 per Constant
    active_wires = (2 * gate + conn) / (2 * total)
    return total, conn, gate, const, active_wires


def analyze_mux_layers(model):
    layers = [(name, mod) for name, mod in model.named_modules() if hasattr(mod, "theta")]
    layer_stats = []
    grand_counts = torch.zeros(16, dtype=torch.long)

    # 1. Cross-Layer Comparison Summary
    print("=" * 84)
    print("1. CROSS-LAYER COMPARISON SUMMARY")
    print("=" * 84)
    print(
        f"{'Layer':<15} {'Type':<9} {'MUXes':>6} {'Conn %':>8} "
        f"{'Gate %':>8} {'Const %':>8} {'Wire Use':>9} {'|θ| Mean':>9}"
    )
    print("-" * 84)

    for name, mod in layers:
        theta = mod.theta.detach().cpu()
        counts = _count_gates(theta)
        grand_counts += counts
        total, conn, gate, const, wire_use = _summarize_counts(counts)
        theta_conf = theta.abs().mean().item()

        layer_stats.append((name, mod, theta, counts))
        print(
            f"{name:<15} {mod.__class__.__name__:<9} {total:>6} "
            f"{conn / total:>7.1%} {gate / total:>7.1%} {const / total:>7.1%} "
            f"{wire_use:>8.1%} {theta_conf:>9.2f}"
        )

    g_total, g_conn, g_gate, g_const, g_wires = _summarize_counts(grand_counts)
    print("-" * 84)
    print(
        f"{'TOTAL':<15} {'All':<9} {g_total:>6} "
        f"{g_conn / g_total:>7.1%} {g_gate / g_total:>7.1%} {g_const / g_total:>7.1%} "
        f"{g_wires:>8.1%} {'-':>9}"
    )

    # 2. MuxConv Tree-Stage Breakdown (Stage 1: 4 mux -> Stage 2: 2 mux -> Stage 3: 1 mux)
    print("\n" + "=" * 84)
    print("2. MUXCONV TREE-STAGE BREAKDOWN (4 -> 2 -> 1)")
    print("=" * 84)
    for name, mod, theta, _ in layer_stats:
        if theta.ndim != 3:  # Skip MuxDense (2D theta)
            continue
        print(f"\nLayer: {name} (Kernels: {theta.size(0)}, MUXes/kernel: 7)")
        print(f"{'Stage':<22} {'MUXes':>6} {'Conn %':>8} {'Gate %':>8} {'Const %':>8} {'Top Function':>14}")
        print("-" * 72)

        stages = [
            ("Stage 1 (rows 0..3)", theta[:, 0:4, :]),
            ("Stage 2 (rows 4..5)", theta[:, 4:6, :]),
            ("Stage 3 (row 6)",     theta[:, 6:7, :]),
        ]
        for stage_label, s_theta in stages:
            s_counts = _count_gates(s_theta)
            st, sc, sg, sk, _ = _summarize_counts(s_counts)
            top_id = s_counts.argmax().item()
            top_fn = f"{GATE_TABLE[top_id][2]} ({s_counts[top_id] / st:.0%})"
            print(
                f"{stage_label:<22} {st:>6} {sc / st:>7.1%} {sg / st:>7.1%} "
                f"{sk / st:>7.1%} {top_fn:>14}"
            )

    # 3. Full 16-Combination Breakdown Per Layer
    print("\n" + "=" * 84)
    print("3. DETAILED 16-GATE BREAKDOWN BY LAYER")
    print("=" * 84)
    for name, mod, _, counts in layer_stats:
        total = counts.sum().item()
        print(f"\n[{name} - {mod.__class__.__name__} | {total} MUXes]")
        print(f"{'Bits':<6} {'Function':<10} {'Category':<12} {'Count':>7} {'Share':>8}")
        print("-" * 47)
        for gid, bits_str, fn_name, cat in GATE_TABLE:
            c = counts[gid].item()
            print(f"{bits_str:<6} {fn_name:<10} {cat:<12} {c:>7} {c / total:>7.1%}")


# Run analysis
analyze_mux_layers(model)
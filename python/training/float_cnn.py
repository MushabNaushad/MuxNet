import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from dataloader import (
    CharDataset,
    ThermThresh,
    evaluate_per_source,
    evaluate_per_class,
    print_top_confusions,
    evaluate_format_constrained_per_source,
)


class FloatCNN(torch.nn.Module):
    def __init__(self, use_therm=True):
        super().__init__()
        self.use_therm = use_therm
        self.thresh = ThermThresh()
        in_ch = 3 if use_therm else 1

        def block(i, o):
            return [torch.nn.Conv2d(i, o, 3, padding=1), torch.nn.BatchNorm2d(o), torch.nn.ReLU()]

        self.features = torch.nn.Sequential(
            *block(in_ch, 32),
            torch.nn.MaxPool2d(2),
            *block(32, 64),
            torch.nn.MaxPool2d(2),
            *block(64, 128),
        )

        self.classifier = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(128 * 6 * 4, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(256, 36),
        )

    def forward(self, x):
        if self.use_therm:
            x = self.thresh(x)  # (B, 1, 24, 16) -> (B, 3, 24, 16), same bits as the mux-net sees
        return self.classifier(self.features(x))


def run(mode, epochs, device, train_loader, val_loader, train_eval_loader):
    print("\n" + "#" * 84)
    print(f"FLOAT CNN | input = {mode}")
    print("#" * 84)

    model = FloatCNN(use_therm=(mode == "therm")).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = torch.nn.CrossEntropyLoss()
    best_val_acc = 0.0
    ckpt = f"best_float_{mode}.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    val_correct += (model(images).argmax(dim=1) == labels).sum().item()
                    val_total += labels.size(0)
            val_acc = val_correct / val_total

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), ckpt)

            print(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"Train Loss: {total_loss / total:.4f}, Acc: {correct / total:.2%} | "
                f"Val Acc: {val_acc:.2%}"
            )

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    evaluate_per_source(model, val_loader, device)
    evaluate_per_class(model, val_loader, device)
    print_top_confusions(model, val_loader, device, top_k=15)
    evaluate_format_constrained_per_source(model, val_loader, device)
    print("\n===== TRAIN SPLIT =====")
    evaluate_per_source(model, train_eval_loader, device)
    evaluate_format_constrained_per_source(model, train_eval_loader, device)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", choices=["therm", "grey", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()

    ROOT = Path(__file__).resolve().parents[2]
    TILES_DIR = ROOT / "data" / "tiles"

    train_dataset = CharDataset(TILES_DIR, split="train", augment=False)
    train_eval_dataset = CharDataset(TILES_DIR, split="train")
    val_dataset = CharDataset(TILES_DIR, split="val")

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

    train_eval_loader = DataLoader(
        train_eval_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modes = ["therm", "grey"] if args.input == "both" else [args.input]
    for mode in modes:
        run(mode, args.epochs, device, train_loader, val_loader, train_eval_loader)
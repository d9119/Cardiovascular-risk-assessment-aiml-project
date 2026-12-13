import torch
import timm
import argparse
from torch.utils.data import DataLoader, Subset
from torch import nn
from dataset import ChestXrayDataset, LABEL_COLS
import os
import random

def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 🔒 LIMIT DATASET SIZE HERE
    MAX_TRAIN_SAMPLES = 2500
    MAX_VAL_SAMPLES   = 500

    train_ds = ChestXrayDataset(args.train_csv, train=True)
    val_ds   = ChestXrayDataset(args.val_csv, train=False)

    # ✅ Subset the datasets
    train_indices = list(range(len(train_ds)))
    random.shuffle(train_indices)
    train_indices = train_indices[:min(MAX_TRAIN_SAMPLES, len(train_indices))]

    val_indices = list(range(len(val_ds)))
    random.shuffle(val_indices)
    val_indices = val_indices[:min(MAX_VAL_SAMPLES, len(val_indices))]

    train_ds = Subset(train_ds, train_indices)
    val_ds   = Subset(val_ds, val_indices)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size)

    model = timm.create_model(
        "resnet50",
        pretrained=True,
        num_classes=len(LABEL_COLS)
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_loss = float("inf")
    os.makedirs(args.output, exist_ok=True)

    for epoch in range(args.epochs):
        print(f"\n🚀 Starting Epoch {epoch+1}/{args.epochs}")
        model.train()

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                val_loss += criterion(outputs, labels).item()

        val_loss /= len(val_loader)

        print(f"✅ Epoch {epoch+1}/{args.epochs} completed | Val Loss: {val_loss:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), f"{args.output}/best_model.pt")

    print("Training complete")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    train(args)

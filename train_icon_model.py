import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from SmallIconCNN import SmallIconCNN
from IconDataset import IconDataset


# -------- CONFIG --------
CHAMPION = "garen"
DATASET_PATH = f"./dataset_{CHAMPION}"

BATCH_SIZE = 64
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 1e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------- TRAIN LOOP CONTROL --------
TARGET_ACC = 0.90


# -------- FUNCTION --------

def train_once():

    dataset = IconDataset(DATASET_PATH)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

    model = SmallIconCNN().to(DEVICE)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_acc = 0.0
    best_epoch = 0

    best_path = f"{CHAMPION}_icon_classifier_best.pth"

    for epoch in range(EPOCHS):

        # -------- TRAIN --------
        model.train()

        train_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [TRAIN]")

        for images, labels in loop:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE).float().unsqueeze(1)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        train_loss /= len(train_loader)

        # -------- VALIDATION --------
        model.eval()

        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE).float().unsqueeze(1)

                outputs = model(images)

                loss = criterion(outputs, labels)
                val_loss += loss.item()

                preds = (outputs > 0.5).float()
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = correct / total

        print(f"\nEpoch {epoch+1}")
        print(f"Train loss: {train_loss:.4f}")
        print(f"Val loss: {val_loss:.4f}")
        print(f"Val acc: {val_acc:.4f}")

        # -------- SAVE BEST --------
        ratio = val_loss / (train_loss + 1e-8)

        if val_acc > best_acc and ratio < 2.0:
            best_acc = val_acc
            best_epoch = epoch + 1

            torch.save(model.state_dict(), best_path)
            print("💾 Best model saved")

    return best_acc, best_epoch


# -------- OUTER LOOP --------

if __name__ == "__main__":

    attempt = 0
    best_global_acc = 0.0
    best_global_epoch = 0

    while best_global_acc < TARGET_ACC:

        attempt += 1
        print(f"\n==============================")
        print(f"🔁 Training attempt {attempt}")
        print(f"==============================\n")

        acc, epoch = train_once()

        print(f"\n📊 Attempt {attempt} result:")
        print(f"Best val acc: {acc:.4f} at epoch {epoch}")

        if acc > best_global_acc:
            best_global_acc = acc
            best_global_epoch = epoch

        print(f"\n🏁 Current best: {best_global_acc:.4f}")

    print("\n🎯 TRAINING COMPLETE")
    print(f"Best accuracy: {best_global_acc:.4f} at epoch {best_global_epoch}")
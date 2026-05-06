import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from SmallMapNet import SmallMapNet
from MinimapDataset import MinimapDataset

# -------- CONFIG --------
IMAGES_PATH = "./training_images_full"
LABELS_PATH = "./labels"

BATCH_SIZE = 8
LEARNING_RATE = 1e-3
EPOCHS = 15

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------- DATASET --------
dataset = MinimapDataset(IMAGES_PATH, LABELS_PATH)

train_size = int(0.9 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# -------- MODEL --------
model = SmallMapNet().to(DEVICE)

criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0]).to(DEVICE))
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# -------- TRAIN LOOP --------
for epoch in range(EPOCHS):

    model.train()
    train_loss = 0.0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ---- VALIDATION ----
    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

    val_loss /= len(val_loader)

    print(f"[{epoch+1}/{EPOCHS}] train={train_loss:.4f} | val={val_loss:.4f}")

# -------- SAVE --------
torch.save(model.state_dict(), "minimap_icons_detector.pth")

print("Modèle sauvegardé !")
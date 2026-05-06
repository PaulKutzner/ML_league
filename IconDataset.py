import os
import torch
from torch.utils.data import Dataset
import cv2

class IconDataset(Dataset):

    def __init__(self, root_dir):
        self.root_dir = root_dir

        self.files = [
            f for f in os.listdir(root_dir)
            if f.endswith(".bmp")
        ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        img_name = self.files[idx]

        img_path = os.path.join(self.root_dir, img_name)
        label_path = os.path.join(
            self.root_dir,
            img_name.replace(".bmp", ".txt")
        )

        # -------- IMAGE --------
        img = cv2.imread(img_path)

        if img is None:
            raise ValueError(f"Image invalide: {img_path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.tensor(img).permute(2, 0, 1).float() / 255.0

        # -------- LABEL --------
        with open(label_path, "r") as f:
            label = f.read().strip()

        label = 1.0 if label == "True" else 0.0
        label = torch.tensor(label, dtype=torch.float32)

        return img, label
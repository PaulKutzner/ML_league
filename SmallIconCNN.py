import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallIconCNN(nn.Module):

    def __init__(self, input_size=(48, 48)):
        super().__init__()

        # -------- ENCODER --------
        self.features = nn.Sequential(

            # 3 → 32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 32 → 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 64 → 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 128 → 256
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # -------- CALCUL DYNAMIQUE TAILLE --------
        with torch.no_grad():
            dummy = torch.zeros(1, 3, input_size[0], input_size[1])
            out = self.features(dummy)
            self.flatten_dim = out.view(1, -1).shape[1]

        # -------- CLASSIFIER --------
        self.classifier = nn.Sequential(
            nn.Linear(self.flatten_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        x = torch.sigmoid(x)
        return x
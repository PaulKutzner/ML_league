import torch
import cv2
import numpy as np
import os

from SmallMapNet import SmallMapNet
from SmallIconCNN import SmallIconCNN


# ---------------- CONFIG ----------------
FOLDER = "./training_images_full"
HEATMAP_MODEL_PATH = "minimap_icons_detector.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

THRESHOLD = 0.025
PATCH_SIZE = 48

CHAMPIONS = [
    "garen", "yone", "lux", "caitlyn", "senna",
    "sion", "twitch", "aurelionsol", "kindred"
]


# ---------------- LOAD MODELS ----------------
heatmap_model = SmallMapNet().to(DEVICE)
heatmap_model.load_state_dict(torch.load(HEATMAP_MODEL_PATH, map_location=DEVICE))
heatmap_model.eval()

ICON_MODELS = {}

for champ in CHAMPIONS:
    model = SmallIconCNN().to(DEVICE)
    model.load_state_dict(torch.load(f"{champ}_icon_classifier_best.pth", map_location=DEVICE))
    model.eval()
    ICON_MODELS[champ] = model


# ---------------- FILE FILTER ----------------
def get_image_list():

    files = []

    for i in range(1, 97):
        path = os.path.join(FOLDER, f"{i}.bmp")
        if os.path.exists(path):
            files.append(path)

    return files


# ---------------- RUN ----------------
image_paths = get_image_list()

for path in image_paths:

    img = cv2.imread(path)
    if img is None:
        continue

    original = img.copy()

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb / 255.0

    img_tensor = torch.tensor(img_norm).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE)

    # ======================================================
    # 🔥 HEATMAP
    # ======================================================
    with torch.no_grad():
        heatmaps = torch.sigmoid(heatmap_model(img_tensor))[0].cpu().numpy()

    detections = []

    # ======================================================
    # 🔥 POINT DETECTION
    # ======================================================
    for c in range(2):

        heatmap = heatmaps[c]

        mask = (heatmap > THRESHOLD).astype(np.uint8)

        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:

            if cv2.contourArea(cnt) < 5:
                continue

            x, y, w, h = cv2.boundingRect(cnt)

            cx = x + w // 2
            cy = y + h // 2

            # ======================================================
            # 🔥 PATCH CLASSIFICATION ONLY
            # ======================================================
            x1 = max(0, cx - PATCH_SIZE // 2)
            y1 = max(0, cy - PATCH_SIZE // 2)
            x2 = x1 + PATCH_SIZE
            y2 = y1 + PATCH_SIZE

            patch = original[y1:y2, x1:x2]

            if patch.shape[:2] != (PATCH_SIZE, PATCH_SIZE):
                continue

            patch_rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
            patch_rgb = patch_rgb / 255.0

            patch_tensor = torch.tensor(patch_rgb).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE)

            best_champ = None
            best_score = 0

            with torch.no_grad():
                for champ, model in ICON_MODELS.items():
                    score = model(patch_tensor).item()

                    if score > best_score:
                        best_score = score
                        best_champ = champ

            detections.append((cx, cy, best_champ, best_score))

    # ======================================================
    # 🔥 DRAW RESULTS
    # ======================================================
    for cx, cy, champ, score in detections:

        cv2.circle(original, (cx, cy), 5, (0, 255, 0), -1)

        cv2.putText(
            original,
            f"{champ} {score:.2f}",
            (cx + 5, cy - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
        )

    print("\n" + "=" * 40)
    print(f"Image: {os.path.basename(path)}")
    for d in detections:
        print(d)

    cv2.imshow("Minimap Detection", original)

    if cv2.waitKey(0) == 27:
        break

cv2.destroyAllWindows()
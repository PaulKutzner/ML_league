import torch
import cv2
import numpy as np
import os

from SmallMapNet import SmallMapNet

# -------- CONFIG --------
FOLDER = "./training_images"
MODEL_PATH = "minimap_icons_detector.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

THRESHOLD = 0.025  # plus réaliste avec sigmoid

# -------- LOAD MODEL --------
model = SmallMapNet().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# -------- LOOP SUR LES IMAGES --------
for img_name in os.listdir(FOLDER):

    IMAGE_PATH = os.path.join(FOLDER, img_name)

    img = cv2.imread(IMAGE_PATH)
    if img is None:
        continue

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb / 255.0

    img_tensor = torch.tensor(img_norm).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE)

    # -------- INFERENCE --------
    with torch.no_grad():
        output = model(img_tensor)  # logits

        # 🔥 IMPORTANT : appliquer sigmoid ici
        output = torch.sigmoid(output)

    heatmaps = output[0].cpu().numpy()  # (2, H, W)

    result_img = img.copy()
    colors = [(255, 0, 0), (0, 0, 255)]  # bleu / rouge

    # -------- POST-PROCESSING --------
    for c in range(2):
        heatmap = heatmaps[c]

        # --- Seuil ---
        mask = (heatmap > THRESHOLD).astype(np.uint8)

        # --- Nettoyage ---
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # --- Contours ---
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)

            # filtre anti-bruit
            if area < 5:
                continue

            x, y, w, h = cv2.boundingRect(cnt)

            cx = x + w // 2
            cy = y + h // 2

            cv2.circle(result_img, (cx, cy), 4, colors[c], -1)

    # -------- DISPLAY --------
    cv2.imshow("Detections", result_img)
    key = cv2.waitKey(0)

    if key == 27:  # ESC pour quitter
        break

cv2.destroyAllWindows()
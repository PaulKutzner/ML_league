import cv2
import torch
import numpy as np
import os

from SmallMapNet import SmallMapNet
from SmallIconCNN import SmallIconCNN


# ---------------- CONFIG ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

HEATMAP_MODEL_PATH = "minimap_icons_detector.pth"
IMAGES_FOLDER = "./training_images_full"
OUTPUT_FOLDER = "./results"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

CHAMPIONS = [
    "garen", "yone", "lux", "caitlyn", "senna",
    "sion", "twitch", "aurelionsol", "kindred"
]

THRESHOLD_HEATMAP = 0.2
THRESHOLD_ICON = 0.5

PATCH_SIZE = 48
STEP = 12


# ---------------- LOAD MODELS ----------------
heatmap_model = SmallMapNet().to(DEVICE)
heatmap_model.load_state_dict(torch.load(HEATMAP_MODEL_PATH, map_location=DEVICE))
heatmap_model.eval()

ICON_MODELS = {}
for champ in CHAMPIONS:
    path = f"{champ}_icon_classifier_best.pth"

    if not os.path.exists(path):
        print(f"❌ Missing model: {path}")
        continue

    model = SmallIconCNN().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()

    ICON_MODELS[champ] = model


# ---------------- UTILS ----------------
def crop_minimap(frame):
    h, w = frame.shape[:2]
    size = int(min(h, w) * 0.22)
    x = w - size - int(w * 0.02)
    y = h - size - int(h * 0.02)
    return frame[y:y+size, x:x+size]


def preprocess(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    return torch.tensor(img).permute(2,0,1).float().unsqueeze(0).to(DEVICE)


def get_heatmap(minimap):
    with torch.no_grad():
        out = heatmap_model(preprocess(minimap))[0].cpu().numpy()
    return out[0]


def extract_candidates(heatmap):
    candidates = []
    h, w = heatmap.shape

    for y in range(0, h - PATCH_SIZE, STEP):
        for x in range(0, w - PATCH_SIZE, STEP):
            patch = heatmap[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            score = np.mean(patch)

            if score > THRESHOLD_HEATMAP:
                candidates.append((x, y, score))

    return candidates


def classify_patch(patch):
    patch = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
    patch = patch / 255.0
    patch = torch.tensor(patch).permute(2,0,1).float().unsqueeze(0).to(DEVICE)

    scores = {}
    with torch.no_grad():
        for champ, model in ICON_MODELS.items():
            scores[champ] = model(patch).item()

    return scores


def remove_duplicates(detections, distance=20):
    filtered = []

    for d in detections:
        keep = True

        for f in filtered:
            dx = d["x"] - f["x"]
            dy = d["y"] - f["y"]

            if (dx*dx + dy*dy) < distance*distance:
                if d["score"] > f["score"]:
                    filtered.remove(f)
                else:
                    keep = False
                break

        if keep:
            filtered.append(d)

    return filtered


# ---------------- MAIN ----------------
def process_frame(frame):

    minimap = crop_minimap(frame)
    heatmap = get_heatmap(minimap)
    candidates = extract_candidates(heatmap)

    detections = []

    for x, y, _ in candidates:

        patch = minimap[y:y+PATCH_SIZE, x:x+PATCH_SIZE]

        if patch.shape[:2] != (PATCH_SIZE, PATCH_SIZE):
            continue

        scores = classify_patch(patch)

        best_champ = max(scores, key=scores.get)
        best_score = scores[best_champ]

        if best_score > THRESHOLD_ICON:
            detections.append({
                "champion": best_champ,
                "x": x,
                "y": y,
                "score": best_score
            })

    return minimap, remove_duplicates(detections)


def draw_results(minimap, detections):

    output = minimap.copy()

    for d in detections:
        x, y = d["x"], d["y"]
        champ = d["champion"]
        score = d["score"]

        # point
        cv2.circle(output, (x, y), 5, (0,255,0), -1)

        # texte
        cv2.putText(output,
                    f"{champ} {score:.2f}",
                    (x+5, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255,255,255), 1)

    return output


# ---------------- RUN ----------------
for i in range(1, 97):

    path = os.path.join(IMAGES_FOLDER, f"{i}.bmp")
    frame = cv2.imread(path)

    if frame is None:
        continue

    minimap, detections = process_frame(frame)
    output = draw_results(minimap, detections)

    print(f"\nImage {i}")
    print(detections)

    # affichage
    cv2.imshow("Detections", output)
    cv2.waitKey(1)

    # sauvegarde
    save_path = os.path.join(OUTPUT_FOLDER, f"{i}_result.bmp")
    cv2.imwrite(save_path, output)

cv2.destroyAllWindows()
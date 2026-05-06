import os
import json
import random
import cv2
import numpy as np

# ---------------- CONFIG ----------------
ICONS_FOLDER = "./minimap_icons"
IMAGES_FOLDER = "./training_images_full"

JSON_FILES = [
    "centered_alone.json",
    "uncentered_alone.json",
    "side_cut.json",
    "corner_cut.json",
    "covered_overlap_10_30.json",
    "covered_overlap_30-50.json",
    "covered_overlap_50-80.json",
    "empties.json"
]

CHAMPIONS = [
    "garen",
    "yone",
    "lux",
    "caitlyn",
    "senna",
    "sion",
    "twitch",
    "aurelionsol",
    "kindred"
]

OUTPUT_SIZE = 48
DATASET_SIZE_PER_CHAMP = 1500

TARGET_RATIO = 0.6

INTERPOLATIONS = [
    cv2.INTER_NEAREST,
    cv2.INTER_LINEAR,
    cv2.INTER_CUBIC,
    cv2.INTER_LANCZOS4
]


# ---------------- LOAD ICONS ----------------
def load_icons():
    icons = {}
    for f in os.listdir(ICONS_FOLDER):
        if f.endswith(".png"):
            name = os.path.splitext(f)[0].lower()
            path = os.path.join(ICONS_FOLDER, f)
            icons[name] = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return icons


# ---------------- RESIZE SAFE (FIX RADIUS) ----------------
def resize_icon(icon, radius=None):
    interp = random.choice(INTERPOLATIONS)

    if radius is None:
        size = OUTPUT_SIZE
    else:
        size = int(radius * 1.2)  # au lieu de 2.0
        size = max(18, min(size, 28))

    resized = cv2.resize(icon, (size, size), interpolation=interp)

    canvas = np.zeros((OUTPUT_SIZE, OUTPUT_SIZE, 4), dtype=np.uint8)

    x = (OUTPUT_SIZE - size) // 2
    y = (OUTPUT_SIZE - size) // 2

    canvas[y:y+size, x:x+size] = resized

    return canvas


# ---------------- OVERLAY SAFE ----------------
def overlay(bg, icon):
    if icon.shape[2] == 4:
        alpha = icon[:, :, 3] / 255.0
        alpha = np.stack([alpha]*3, axis=-1)

        fg = icon[:, :, :3].astype(np.float32)
        bg = bg.astype(np.float32)

        out = bg * (1 - alpha) + fg * alpha
        return out.astype(np.uint8)

    bg[:] = icon[:, :, :3]
    return bg


# ---------------- CROP SAFE ----------------
def crop_patch(img_path, x, y):
    img = cv2.imread(img_path)
    if img is None:
        return None

    h, w = img.shape[:2]

    if x < 0 or y < 0 or x + OUTPUT_SIZE > w or y + OUTPUT_SIZE > h:
        return None

    return img[y:y+OUTPUT_SIZE, x:x+OUTPUT_SIZE]


# ---------------- OVERLAP ----------------
def paste_random_offset(bg, icon):
    offset = 10
    dx = random.randint(-offset, offset)
    dy = random.randint(-offset, offset)

    h, w = icon.shape[:2]

    x1 = max(0, dx)
    y1 = max(0, dy)

    x2 = min(OUTPUT_SIZE, dx + w)
    y2 = min(OUTPUT_SIZE, dy + h)

    ix1 = max(0, -dx)
    iy1 = max(0, -dy)

    ix2 = ix1 + (x2 - x1)
    iy2 = iy1 + (y2 - y1)

    icon_crop = icon[iy1:iy2, ix1:ix2]

    region = bg[y1:y2, x1:x2]
    bg[y1:y2, x1:x2] = overlay(region.copy(), icon_crop)

    return bg


# ---------------- MAIN GENERATION ----------------
def generate_dataset(champion):

    champion = champion.lower()

    out_folder = f"./dataset_{champion}"
    os.makedirs(out_folder, exist_ok=True)

    icons = load_icons()
    icon_names = list(icons.keys())

    all_labels = []
    for jf in JSON_FILES:
        with open(jf, "r") as f:
            data = json.load(f)
            all_labels.extend(data)

    true_count = 0
    false_count = 0

    for i in range(DATASET_SIZE_PER_CHAMP):

        entry = random.choice(all_labels)

        img_name = os.path.basename(entry["image"])
        img_path = os.path.join(IMAGES_FOLDER, img_name)

        x = int(entry["x"])
        y = int(entry["y"])
        radius = entry.get("radius", 32)

        patch = crop_patch(img_path, x, y)
        if patch is None:
            continue

        force_true = random.random() < TARGET_RATIO
        label = False

        # -------- SIMPLE --------
        if force_true:
            icon = resize_icon(icons[champion], radius)
            patch = overlay(patch, icon)
            label = True
            true_count += 1
        else:
            champ = random.choice(icon_names)
            if champ == champion:
                champ = random.choice(icon_names)

            icon = resize_icon(icons[champ], radius)
            patch = overlay(patch, icon)

            label = False
            false_count += 1

        # -------- OVERLAP --------
        if random.random() < 0.45:

            if force_true:
                c1 = champion
                c2 = random.choice(icon_names)
            else:
                c1 = random.choice(icon_names)
                c2 = random.choice(icon_names)

            icon1 = resize_icon(icons[c1], radius)
            icon2 = resize_icon(icons[c2], radius)

            patch = paste_random_offset(patch, icon1)
            patch = paste_random_offset(patch, icon2)

            label = (c1 == champion or c2 == champion)

        # -------- SAVE --------
        cv2.imwrite(os.path.join(out_folder, f"{i:06d}.bmp"), patch)

        with open(os.path.join(out_folder, f"{i:06d}.txt"), "w") as f:
            f.write("True" if label else "False")

    print("Dataset OK ✔")
    print(f"True: {true_count} | False: {false_count}")


# ---------------- RUN ----------------
if __name__ == "__main__":
    for champ in CHAMPIONS:
        print(f"\nGenerating dataset for {champ}...")
        generate_dataset(champ)
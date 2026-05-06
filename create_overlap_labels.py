import cv2
import json
import os
import numpy as np
import random as rd

# --- Config ---
image_dir = "./training_images_full"
output_json = "./covered_overlap_50-80.json"  # icon1 = covered, icon2 = covering
square_size = 48
zoom_factor = 3  # visual zoom multiplier
default_icon_radius = 38
radius_step = 2  # pixels per wheel tick

# --- Load image list ---
image_files = sorted([
    f for f in os.listdir(image_dir)
    if f.lower().endswith((".png", ".bmp", ".jpg"))
])

# --- Load or init JSON ---
if os.path.exists(output_json):
    with open(output_json, "r") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            data = []
else:
    data = []

# --- State variables ---
drawing_square = False
drawing_icon = False
square_center = None
icon1_center = None
icon2_center = None
icon_stage = 0  # 0 = none, 1 = first icon, 2 = second icon
icon1_radius = default_icon_radius
icon2_radius = default_icon_radius
current_image_index = 0


def draw_overlay_zoomed(img_zoomed):
    """Draw overlays on the zoomed display."""
    preview = img_zoomed.copy()

    # Square
    if square_center is not None:
        x, y = square_center
        zx, zy = int(x * zoom_factor), int(y * zoom_factor)
        half = int(square_size * zoom_factor / 2)
        cv2.rectangle(preview, (zx - half, zy - half),
                      (zx + half, zy + half), (255, 0, 0), 2)

    # Icon 1 (green)
    if icon1_center is not None:
        cx, cy = icon1_center
        cv2.circle(preview, (int(cx * zoom_factor), int(cy * zoom_factor)),
                   int(icon1_radius), (0, 255, 0), 2)

    # Icon 2 (red)
    if icon2_center is not None:
        cx, cy = icon2_center
        cv2.circle(preview, (int(cx * zoom_factor), int(cy * zoom_factor)),
                   int(icon2_radius), (0, 255, 0), 2)

    return preview


def mouse_event(event, x, y, flags, param):
    global drawing_square, drawing_icon, square_center
    global icon1_center, icon2_center, icon_stage
    global icon1_radius, icon2_radius

    x_orig = int(x / zoom_factor)
    y_orig = int(y / zoom_factor)

    # Left click down → start placing
    if event == cv2.EVENT_LBUTTONDOWN:
        if square_center is None:
            drawing_square = True
            square_center = (x_orig, y_orig)
        elif icon_stage == 0:
            drawing_icon = True
            icon_stage = 1
            icon1_center = (x_orig, y_orig)
            icon1_radius = default_icon_radius
        elif icon_stage == 1:
            drawing_icon = True
            icon_stage = 2
            icon2_center = (x_orig, y_orig)
            icon2_radius = default_icon_radius

    # Move → update current element
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing_square:
            square_center = (x_orig, y_orig)
        elif drawing_icon:
            if icon_stage == 1:
                icon1_center = (x_orig, y_orig)
            elif icon_stage == 2:
                icon2_center = (x_orig, y_orig)

    # Mouse wheel → resize current icon
    elif event == cv2.EVENT_MOUSEWHEEL:
        if drawing_icon:
            delta = radius_step if flags > 0 else -radius_step
            if icon_stage == 1:
                icon1_radius = max(3, icon1_radius + delta)
            elif icon_stage == 2:
                icon2_radius = max(3, icon2_radius + delta)

    # Release → stop drawing
    elif event == cv2.EVENT_LBUTTONUP:
        drawing_square = False
        drawing_icon = False


# --- Main loop ---
while current_image_index < len(image_files):
    img_path = os.path.join(image_dir, image_files[current_image_index])
    image = cv2.imread(img_path)
    if image is None:
        print(f"⚠️ Could not read {img_path}")
        current_image_index +=1
        continue

    image_zoomed = cv2.resize(
        image,
        (image.shape[1]*zoom_factor, image.shape[0]*zoom_factor),
        interpolation=cv2.INTER_NEAREST,
    )

    print(f"🖼️ Labeling image {current_image_index+1}/{len(image_files)}: {image_files[current_image_index]}")

    # Reset for each image
    square_center = None
    icon1_center = None
    icon2_center = None
    icon_stage = 0
    icon1_radius = default_icon_radius
    icon2_radius = default_icon_radius

    cv2.namedWindow("Label", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Label", image_zoomed.shape[1], image_zoomed.shape[0])
    cv2.setMouseCallback("Label", mouse_event)

    while True:
        overlay = draw_overlay_zoomed(image_zoomed)
        cv2.imshow("Label", overlay)
        key = cv2.waitKey(20) & 0xFF

        # SPACEBAR → save label
        if key == 32:
            if square_center and icon1_center and icon2_center:
                sx, sy = square_center
                ix1, iy1 = icon1_center
                ix2, iy2 = icon2_center
                rel1_x = ix1 - (sx - square_size // 2)
                rel1_y = iy1 - (sy - square_size // 2)
                rel2_x = ix2 - (sx - square_size // 2)
                rel2_y = iy2 - (sy - square_size // 2)

                entry = {
                    "image": img_path.replace("\\", "/"),
                    "x": int(sx - square_size // 2),
                    "y": int(sy - square_size // 2),
                    "icon_1_x": int(rel1_x),
                    "icon_1_y": int(rel1_y),
                    "icon_2_x": int(rel2_x),
                    "icon_2_y": int(rel2_y),
                    "icon_1_radius": int(icon1_radius),
                    "icon_2_radius": int(icon2_radius),
                }

                data.append(entry)
                with open(output_json, "w") as f:
                    json.dump(data, f, indent=4)
                print(f"✅ Added entry for {image_files[current_image_index]}: {entry}")
            else:
                print("⚠️ You must draw one square and two icons before saving.")

        # ESC → skip to next image
        elif key == 27:
            current_image_index += 1
            cv2.destroyWindow("Label")
            break

cv2.destroyAllWindows()
print("🎉 All images processed.")
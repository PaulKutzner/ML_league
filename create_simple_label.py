import cv2
import json
import os
import numpy as np

# --- Config ---
image_dir = "./training_images_full"
output_json = "corner_cut.json"
square_size = 48
default_icon_size = 38
zoom_factor = 3  # visual zoom multiplier
radius_step = 2  # how much each wheel tick changes the radius (in pixels)

# --- Load image list ---
image_files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith((".bmp"))])

# --- Load existing JSON if available ---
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
icon_center = None
current_icon_radius = default_icon_size
current_image_index = 0


def draw_overlay_zoomed(img_zoomed):
    """Draws overlays directly on the zoomed image."""
    preview = img_zoomed.copy()
    if square_center is not None:
        x, y = square_center
        zx, zy = int(x * zoom_factor), int(y * zoom_factor)
        half = int(square_size * zoom_factor / 2)
        cv2.rectangle(preview, (zx - half, zy - half), (zx + half, zy + half), (255, 0, 0), 2)
    if icon_center is not None and square_center is not None:
        cx, cy = icon_center
        cv2.circle(preview, (int(cx * zoom_factor), int(cy * zoom_factor)),
                   int(current_icon_radius), (0, 0, 255), 2)
    return preview


def mouse_event(event, x, y, flags, param):
    global drawing_square, drawing_icon, square_center, icon_center, current_icon_radius

    # Map screen coordinates back to original image scale
    x_orig = int(x / zoom_factor)
    y_orig = int(y / zoom_factor)

    if event == cv2.EVENT_LBUTTONDOWN:
        if square_center is None:
            drawing_square = True
            square_center = (x_orig, y_orig)
        elif not drawing_icon:
            drawing_icon = True
            icon_center = (x_orig, y_orig)
            current_icon_radius = default_icon_size

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing_square:
            square_center = (x_orig, y_orig)
        elif drawing_icon:
            icon_center = (x_orig, y_orig)

    elif event == cv2.EVENT_MOUSEWHEEL:
        # Adjust radius dynamically while drawing icon
        if drawing_icon:
            if flags > 0:
                current_icon_radius += radius_step
            else:
                current_icon_radius = max(3, current_icon_radius - radius_step)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing_square = False
        if drawing_icon:
            drawing_icon = False


# --- Main loop over images ---
while current_image_index < len(image_files):
    img_path = os.path.join(image_dir, image_files[current_image_index])
    image = cv2.imread(img_path)
    if image is None:
        print(f"⚠️ Could not read {img_path}")
        current_image_index += 1
        continue

    # Create zoomed image for display
    image_zoomed = cv2.resize(image, (image.shape[1]*zoom_factor, image.shape[0]*zoom_factor),
                              interpolation=cv2.INTER_NEAREST)

    print(f"🖼️ Labeling image {current_image_index+1}/{len(image_files)}: {image_files[current_image_index]}")

    square_center = None
    icon_center = None
    current_icon_radius = default_icon_size

    cv2.namedWindow("Label", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Label", image_zoomed.shape[1], image_zoomed.shape[0])
    cv2.setMouseCallback("Label", mouse_event)

    while True:
        overlay = draw_overlay_zoomed(image_zoomed)
        cv2.imshow("Label", overlay)
        key = cv2.waitKey(20) & 0xFF

        # SPACEBAR → save entry
        if key == 32:  # space
            if square_center and icon_center:
                sx, sy = square_center
                ix, iy = icon_center
                rel_x = ix - (sx - square_size // 2)
                rel_y = iy - (sy - square_size // 2)
                entry = {
                    "image": img_path.replace("\\", "/"),
                    "x": int(sx - square_size // 2),
                    "y": int(sy - square_size // 2),
                    "icon_x": int(rel_x),
                    "icon_y": int(rel_y),
                    "radius": int(current_icon_radius)
                }
                data.append(entry)
                with open(output_json, "w") as f:
                    json.dump(data, f, indent=4)
                print(f"✅ Added entry for {image_files[current_image_index]}: {entry}")
            else:
                print("⚠️ You need both a square and a circle before saving.")

        # ESC → move to next image
        elif key == 27:  # ESC
            current_image_index += 11
            cv2.destroyWindow("Label")
            break

cv2.destroyAllWindows()
print("🎉 All images processed.")
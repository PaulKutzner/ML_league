import cv2
import json
from sys import argv
import os

# --- Configuration ---
circle_radius = 11
zoom = 3  # 2x zoom

# --- Mouse callback ---
def mouse_event(event, x, y, flags, param):
    global drawing, team, current_center, image

    orig_x, orig_y = x // zoom, y // zoom

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        team = "blue"
        current_center = (orig_x, orig_y)
    elif event == cv2.EVENT_RBUTTONDOWN:
        drawing = True
        team = "red"
        current_center = (orig_x, orig_y)

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            current_center = (orig_x, orig_y)
            image = clone.copy()
            # redraw all existing circles
            for obj in label_data["objects"]:
                color = (255, 0, 0) if obj["team"] == "blue" else (0, 0, 255)
                cv2.circle(image, (obj["x"], obj["y"]), circle_radius, color, 1)
            # draw moving circle
            color = (255, 0, 0) if team == "blue" else (0, 0, 255)
            cv2.circle(image, current_center, circle_radius, color, 1)

    elif event == cv2.EVENT_LBUTTONUP or event == cv2.EVENT_RBUTTONUP:
        if drawing:
            drawing = False
            # save coordinates
            label_data["objects"].append({
                "x": current_center[0],
                "y": current_center[1],
                "team": team
            })
            # redraw
            image = clone.copy()
            for obj in label_data["objects"]:
                color = (255, 0, 0) if obj["team"] == "blue" else (0, 0, 255)
                cv2.circle(image, (obj["x"], obj["y"]), circle_radius, color, 2)


images_path = "./training_images/"
labels_path = "./training_labels/"

for img_path in os.listdir(images_path):
    img_path = images_path + img_path
    # --- Load image ---
    image = cv2.imread(img_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {img_path}")

    filename = img_path.split("/")[-1]

    json_filename = filename.replace("bmp", "json")
    json_label_path = labels_path + json_filename

    if os.path.exists(json_label_path):
        continue

    print(f"{json_label_path}")

    clone = image.copy()
    label_data = {"objects": []}

    drawing = False
    team = None
    current_center = (0, 0)

    # --- Setup window ---
    cv2.namedWindow("Image")
    cv2.setMouseCallback("Image", mouse_event)

    # --- Main loop ---
    while True:
        display_image = cv2.resize(image, (image.shape[1]*zoom, image.shape[0]*zoom))
        cv2.imshow("Image", display_image)
        key = cv2.waitKey(20) & 0xFF

        if key == 27:  # ESC
            break
        elif key == 32:  # SPACEBAR
            if label_data["objects"]:
                label_data["objects"].pop()  # remove last circle
                # redraw
                image = clone.copy()
                for obj in label_data["objects"]:
                    color = (255, 0, 0) if obj["team"] == "blue" else (0, 0, 255)
                    cv2.circle(image, (obj["x"], obj["y"]), circle_radius, color, 2)
                print("Last circle removed!")

    cv2.destroyAllWindows()

    # --- Save JSON ---
    with open(json_label_path, "w") as f:
        json.dump(label_data, f, indent=4)

    print(f"Label data saved to {json_label_path}")
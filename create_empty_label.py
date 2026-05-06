import cv2
import os
import json

# -------- CONFIG --------
IMAGES_FOLDER = "./training_images_full"
OUTPUT_FOLDER = "./empty_labels"

BOX_SIZE = 48
SCALE = 2  # zoom affichage

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

image_files = [
    f for f in os.listdir(IMAGES_FOLDER)
    if f.lower().endswith(".bmp")
]

current_index = 0
points = []


# -------- CALLBACK MOUSE --------
def mouse_callback(event, x, y, flags, param):
    global points

    if event == cv2.EVENT_LBUTTONDOWN:
        # conversion coordonnées zoom → original
        orig_x = int(x / SCALE)
        orig_y = int(y / SCALE)

        points = [(orig_x, orig_y)]


# -------- LOOP --------
while current_index < len(image_files):

    img_name = image_files[current_index]
    img_path = os.path.join(IMAGES_FOLDER, img_name)

    img = cv2.imread(img_path)

    if img is None:
        current_index += 1
        continue

    # image zoomée pour annotation
    display_img = cv2.resize(
        img,
        None,
        fx=SCALE,
        fy=SCALE,
        interpolation=cv2.INTER_NEAREST
    )

    clone = display_img.copy()

    cv2.namedWindow("Annotator")
    cv2.setMouseCallback("Annotator", mouse_callback)

    saved = False

    while True:

        display = clone.copy()

        # -------- DESSIN DU CARRÉ --------
        if len(points) > 0:
            x, y = points[0]

            # conversion vers affichage zoomé
            x_vis = int(x * SCALE)
            y_vis = int(y * SCALE)

            box = BOX_SIZE * SCALE // 2

            x1 = max(0, x_vis - box)
            y1 = max(0, y_vis - box)
            x2 = x1 + BOX_SIZE * SCALE
            y2 = y1 + BOX_SIZE * SCALE

            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # -------- INFO --------
        cv2.putText(
            display,
            f"{img_name} ({current_index+1}/{len(image_files)})",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("Annotator", display)

        key = cv2.waitKey(1)

        # -------- SAVE --------
        if key == 32:  # SPACE
            if len(points) > 0:

                x, y = points[0]

                x1 = max(0, x - BOX_SIZE // 2)
                y1 = max(0, y - BOX_SIZE // 2)

                label = {
                    "image": img_path,
                    "x": int(x1),
                    "y": int(y1)
                }

                label_path = os.path.join(
                    OUTPUT_FOLDER,
                    os.path.splitext(img_name)[0] + ".json"
                )

                with open(label_path, "w") as f:
                    json.dump(label, f, indent=4)

                saved = True

            break

        # -------- SKIP --------
        if key == 27:  # ESC
            saved = False
            break

    current_index += 1

cv2.destroyAllWindows()
print("Annotation terminée !")
import cv2
import os
import numpy as np

# ----------------------------
# 1️⃣ Folder Setup
# ----------------------------
input_folder = "data/faces/"
output_folder = "data/processed_faces/"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

IMG_SIZE = 224
count = 0

# ----------------------------
# 2️⃣ Preprocess Faces
# ----------------------------
for file in os.listdir(input_folder):
    if file.endswith(".jpg") or file.endswith(".png"):
        img_path = os.path.join(input_folder, file)

        # Read image
        img = cv2.imread(img_path)

        # Convert BGR → RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Resize image
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Normalize pixel values (0–255 → 0–1)
        img = img / 255.0

        # Save processed image
        save_path = os.path.join(output_folder, f"face_{count}.npy")
        np.save(save_path, img)

        count += 1

print(f"Total processed faces: {count}")

import cv2
import os

# ----------------------------
# 1️⃣ Folder Setup
# ----------------------------
frame_folder = "data/frames/"    # Folder with video frames
face_folder = "data/faces/"      # Folder to save cropped faces

if not os.path.exists(face_folder):
    os.makedirs(face_folder)

# ----------------------------
# 2️⃣ Load Haar Cascade
# ----------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

faces_saved = 0

# ----------------------------
# 3️⃣ Detect & Crop Faces with Filters
# ----------------------------
for file in os.listdir(frame_folder):
    if file.endswith(".jpg") or file.endswith(".png"):
        img_path = os.path.join(frame_folder, file)
        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            # -----------------------
            # Filter 1: Minimum size
            # -----------------------
            if w < 80 or h < 80:
                continue

            # -----------------------
            # Filter 2: Aspect ratio check
            # -----------------------
            ratio = w / h
            if ratio < 0.8 or ratio > 1.2:
                continue

            # -----------------------
            # Crop & Save Face
            # -----------------------
            face_img = img[y:y+h, x:x+w]
            cv2.imwrite(os.path.join(face_folder, f"face_{faces_saved}.jpg"), face_img)
            faces_saved += 1

print(f"Total faces saved: {faces_saved}")

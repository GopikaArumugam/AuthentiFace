import cv2
import mediapipe as mp
import time
import math

# Face Mesh init
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True
)

# Webcam
cap = cv2.VideoCapture(0)

# Landmark indices
LEFT_EYE = 33
RIGHT_EYE = 263
MOUTH = 13

# Distance storage
eye_eye_distances = []
eye_mouth_distances = []

start_time = time.time()

def distance(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        landmarks = result.multi_face_landmarks[0].landmark

        left_eye = landmarks[LEFT_EYE]
        right_eye = landmarks[RIGHT_EYE]
        mouth = landmarks[MOUTH]

        d_eye_eye = distance(left_eye, right_eye)
        d_eye_mouth = distance(left_eye, mouth)

        eye_eye_distances.append(d_eye_eye)
        eye_mouth_distances.append(d_eye_mouth)

    cv2.imshow("Face Mesh Observation", frame)

    # After ~2 seconds
    if time.time() - start_time >= 2:
        print("Eye–Eye distances:", eye_eye_distances)
        print("Eye–Mouth distances:", eye_mouth_distances)
        print("---- Observation Window End ----\n")

        eye_eye_distances.clear()
        eye_mouth_distances.clear()
        start_time = time.time()

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

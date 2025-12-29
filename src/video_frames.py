import cv2
import os

if not os.path.exists("data/frames"):
    os.makedirs("data/frames")

cap = cv2.VideoCapture("samp.mp4") 

count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if count % 10 == 0:
        cv2.imwrite(f"data/frames/frame_{count}.jpg", frame)
    count += 1
    
cap.release()
print(f"Frames saved: {count//10}")

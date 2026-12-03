import cv2
import numpy as np
import matplotlib.pyplot as plt

# Open camera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open camera.")

print(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
print(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(camera.get(cv2.CAP_PROP_FPS))

while camera.isOpened():
    ret, frame = camera.read()

    if not ret:
        break

    cv2.imshow("Real Time Camera", frame)

    key = cv2.waitKey(1) & 0xFF
    # Exit on 'q' or ESC key
    if key in (ord('q'), 27):
        break

    if cv2.getWindowProperty("Real Time Camera", cv2.WND_PROP_VISIBLE) < 1:
        break

camera.release()
cv2.destroyAllWindows()
import cv2

def open_camera(camera_id=0, window_name="Real Time Camera"):
    # Open camera
    camera = cv2.VideoCapture(camera_id)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open camera.")

    print("Frame Width: ", camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    print("Frame Height: ", camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("FPS: ", camera.get(cv2.CAP_PROP_FPS))

    while camera.isOpened():
        ret, frame = camera.read()
        if not ret:
            break

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        # Exit on 'q' or ESC key
        if key in (ord('q'), 27):
            break

        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    open_camera()
import cv2
import time

def open_camera(camera_id=0, frame_callback=None):
    # Open camera
    camera = cv2.VideoCapture(camera_id)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open camera.")

    window_name="Real Time Camera"
    last_timestamp = -1

    print("Frame Width: ", camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    print("Frame Height: ", camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("FPS: ", camera.get(cv2.CAP_PROP_FPS))

    while camera.isOpened():
        ret, frame = camera.read()
        if not ret:
            break

        # Generate timestamp in milliseconds
        timestamp = max(
            time.monotonic_ns() // 1_000_000,
            last_timestamp + 1
        )
        last_timestamp = timestamp

        if frame_callback is not None:
            processed_frame = frame_callback(frame, timestamp)

            if processed_frame is not None:
                frame = processed_frame

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        # Exit on 'q' or ESC key
        if key in (ord('q'), 27):
            break

        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    camera.release()
    cv2.destroyAllWindows()

from pathlib import Path
from threading import Lock
import cv2
import mediapipe as mp

from src.video_input import open_camera
from src.pose_estimation import PoseEstimator


POSE_ESTIMATION_MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "pose_landmarker_full.task"
)

# Connections between pose landmarks for drawing the skeleton
POSE_CONNECTIONS = (
    mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS
)

latest_frame = None
frame_lock = Lock()


def on_result(result, output_image, timestamp):
    global latest_frame

    frame = cv2.cvtColor(
        output_image.numpy_view(),
        cv2.COLOR_RGB2BGR
    )

    h, w = frame.shape[:2]
    # Take landmarks from many poses
    for landmarks in result.pose_landmarks:
        # Draw connections
        for connection in POSE_CONNECTIONS:
            start = landmarks[connection.start]
            end = landmarks[connection.end]

            cv2.line(
                frame,
                (int(start.x * w), int(start.y * h)),
                (int(end.x * w), int(end.y * h)),
                (0, 255, 0),
                2
            )

        # Draw landmarks
        for landmark in landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)

            cv2.circle(
                frame, (x, y), 4, (0, 0, 255), -1
            )

    with frame_lock:
        latest_frame = frame


def main():
    estimator = PoseEstimator(
        model_path=POSE_ESTIMATION_MODEL_PATH,
        mode="LIVE_STREAM",
        callback=on_result
    )

    def process_frame(frame, timestamp):
        estimator.detect_pose(frame, timestamp)
        with frame_lock:
            return latest_frame if latest_frame is not None else frame

    try:
        open_camera(
            camera_id=0,
            frame_callback=process_frame
        )
    finally:
        estimator.close()


if __name__ == "__main__":
    main()
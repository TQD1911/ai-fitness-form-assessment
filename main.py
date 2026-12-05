from pathlib import Path
from threading import Lock

import cv2

from src.video_input import open_camera
from src.pose_estimation import PoseEstimator
from src.preprocessing import PosePreprocessor


POSE_ESTIMATION_MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "pose_landmarker_full.task"
)

latest_frame = None
frame_lock = Lock()
preprocessor = None


def on_result(result, output_image, timestamp):
    global latest_frame

    frame = cv2.cvtColor(
        output_image.numpy_view(),
        cv2.COLOR_RGB2BGR
    )

    h, w = frame.shape[:2]

    if result.pose_landmarks:
        raw_landmarks = result.pose_landmarks[0]

        # Preprocessing
        processed = preprocessor.preprocess_squat(
            raw_landmarks
        )

        landmarks = processed["landmarks"]
        is_valid = processed["is_valid"]

        connections = preprocessor.get_squat_connections()

        # Draw skeleton connections
        for start_name, end_name in connections:
            start = landmarks.get(start_name)
            end = landmarks.get(end_name)

            if (
                start is None
                or end is None
                or start["source"] != "detected"
                or end["source"] != "detected"
            ):
                continue

            cv2.line(
                frame,
                (
                    int(start["x"] * w),
                    int(start["y"] * h)
                ),
                (
                    int(end["x"] * w),
                    int(end["y"] * h)
                ),
                (0, 255, 0),
                2
            )

        # Draw 12 selected landmarks
        for name, landmark in landmarks.items():
            if landmark is None:
                continue

            x = int(landmark["x"] * w)
            y = int(landmark["y"] * h)

            if landmark["source"] == "detected":
                color = (0, 0, 255)
            else:
                color = (0, 255, 255)

            cv2.circle(
                frame,
                (x, y),
                4,
                color,
                -1
            )
            
        # Display preprocessing status
        status = (
            "Landmarks Valid"
            if is_valid
            else "Insufficient Landmarks"
        )

        color = (0, 255, 0) if is_valid else (0, 0, 255)

        font = cv2.FONT_HERSHEY_PLAIN
        font_scale = 1.0
        thickness = 1

        cv2.putText(
            frame,
            status,
            (8, 18),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA
        )

    else:
        cv2.putText(
            frame,
            "No Pose Detected",
            (8, 18),
            cv2.FONT_HERSHEY_PLAIN,
            1.0,
            (0, 0, 255),
            1,
            cv2.LINE_AA
        )

    with frame_lock:
        latest_frame = frame


def main():
    global preprocessor

    preprocessor = PosePreprocessor(
        visibility_threshold=0.5,
        max_missing_frames=3
    )

    estimator = PoseEstimator(
        model_path=POSE_ESTIMATION_MODEL_PATH,
        mode="LIVE_STREAM",
        callback=on_result
    )

    def process_frame(frame, timestamp):
        estimator.detect_pose(frame, timestamp)

        with frame_lock:
            return (
                latest_frame.copy()
                if latest_frame is not None
                else frame
            )

    try:
        open_camera(
            camera_id=0,
            frame_callback=process_frame
        )
    finally:
        estimator.close()


if __name__ == "__main__":
    main()

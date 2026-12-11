from pathlib import Path
from threading import Lock

import cv2

from src.video_input import open_camera
from src.pose_estimation import PoseEstimator
from src.preprocessing import PosePreprocessor

# ------ Show feature for report ------
from src.feature_extraction import FeatureExtractor, TemporalFeatureDeriver

feature_extractor = FeatureExtractor(keep_keypoints=False)
temporal_deriver = TemporalFeatureDeriver()
# ----- end show feature -----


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

        # ------ Show feature for report ------
        ts_s = timestamp / 1000.0 if timestamp is not None else None
        feat_out = feature_extractor.extract(
            processed,
            timestamp=ts_s,
            frame_size=(w, h),
        )
        temp_out = temporal_deriver.update(feat_out, timestamp_s=ts_s)
        f_vals = feat_out["features"]

        def _fmt(val, digits=1, signed=False):
            if val is None:
                return "--"
            spec = f"{'+' if signed else ''}.{digits}f"
            return format(val, spec)

        hud_lines = [
            (
                "Features: READY (34D)" if feat_out["is_usable"] else "Features: PARTIAL",
                (0, 255, 128) if feat_out["is_usable"] else (0, 215, 255),
            ),
            (
                f"Knee L/R   : {_fmt(f_vals.get('left_knee_angle'))} / {_fmt(f_vals.get('right_knee_angle'))} deg",
                (255, 255, 255),
            ),
            (
                f"Hip  L/R   : {_fmt(f_vals.get('left_hip_angle'))} / {_fmt(f_vals.get('right_hip_angle'))} deg",
                (255, 255, 255),
            ),
            (
                f"Ankle L/R  : {_fmt(f_vals.get('left_ankle_angle'))} / {_fmt(f_vals.get('right_ankle_angle'))} deg",
                (255, 255, 255),
            ),
            (
                f"Trunk Incl : {_fmt(f_vals.get('trunk_inclination'))} deg | Diff: {_fmt(f_vals.get('knee_angle_diff'))}",
                (255, 235, 180),
            ),
            (
                f"Stance/Shld: {_fmt(f_vals.get('stance_shoulder_ratio'), 2)} | Knee/Ank: {_fmt(f_vals.get('knee_ankle_ratio'), 2)}",
                (180, 255, 255),
            ),
            (
                f"Foot/Heel D: {_fmt(f_vals.get('foot_distance'), 2)} / {_fmt(f_vals.get('heel_distance'), 2)}",
                (180, 255, 255),
            ),
            (
                f"Hip Center : ({_fmt(f_vals.get('hip_center_x'), 2)}, {_fmt(f_vals.get('hip_center_y'), 2)})",
                (220, 220, 220),
            ),
            (
                f"Knee Vel   : {_fmt(temp_out.get('left_knee_angle_velocity'), 0, True)} / {_fmt(temp_out.get('right_knee_angle_velocity'), 0, True)} deg/s",
                (200, 255, 200),
            ),
            (
                f"Knee Acc   : {_fmt(temp_out.get('left_knee_angle_acceleration'), 0, True)} / {_fmt(temp_out.get('right_knee_angle_acceleration'), 0, True)} deg/s2",
                (200, 255, 200),
            ),
        ]

        box_x1, box_y1 = 6, 26
        line_h = 18
        box_x2 = min(w - 6, box_x1 + 310)
        box_y2 = min(h - 6, box_y1 + 10 + len(hud_lines) * line_h)

        overlay = frame.copy()
        cv2.rectangle(overlay, (box_x1, box_y1), (box_x2, box_y2), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        for idx, (text, text_color) in enumerate(hud_lines):
            y_pos = box_y1 + 16 + idx * line_h
            if y_pos >= h - 4:
                break
            cv2.putText(
                frame,
                text,
                (box_x1 + 8, y_pos),
                cv2.FONT_HERSHEY_PLAIN,
                0.95,
                text_color,
                1,
                cv2.LINE_AA,
            )
        # ----- end show feature -----

    else:
        # ------ Show feature for report ------
        temporal_deriver.reset()
        # ----- end show feature -----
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

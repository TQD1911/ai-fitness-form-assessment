from typing import Optional, Dict, List, Any

class PosePreprocessor:
    # MediaPipe Pose landmark indices
    SQUAT_LANDMARKS = {
        "left_shoulder": 11,
        "right_shoulder": 12,

        "left_hip": 23,
        "right_hip": 24,

        "left_knee": 25,
        "right_knee": 26,

        "left_ankle": 27,
        "right_ankle": 28,

        "left_heel": 29,
        "right_heel": 30,

        "left_foot_index": 31,
        "right_foot_index": 32,
    }

    # Skeleton connections for Squat
    SQUAT_CONNECTIONS = [
        ("left_shoulder", "left_hip"),
        ("left_hip", "left_knee"),
        ("left_knee", "left_ankle"),
        ("left_ankle", "left_heel"),
        ("left_ankle", "left_foot_index"),

        ("right_shoulder", "right_hip"),
        ("right_hip", "right_knee"),
        ("right_knee", "right_ankle"),
        ("right_ankle", "right_heel"),
        ("right_ankle", "right_foot_index"),

        ("left_shoulder", "right_shoulder"),
        ("left_hip", "right_hip"),
    ]

    # Required landmarks for basic Squat analysis
    REQUIRED_GROUPS = {
        "left_leg": [
            "left_hip",
            "left_knee",
            "left_ankle",
        ],

        "right_leg": [
            "right_hip",
            "right_knee",
            "right_ankle",
        ],

        "upper_body": [
            "left_shoulder",
            "right_shoulder",
        ],
    }

    def __init__(self, visibility_threshold: float = 0.5,  max_missing_frames: int = 3):
        
        self.visibility_threshold = visibility_threshold
        self.max_missing_frames = max_missing_frames

        # Store previous valid landmarks
        self.previous_landmarks = {}

        # Track consecutive missing frames per landmark
        self.missing_counts = {}

    def select_squat_landmarks(self, landmarks):
        if not landmarks:
            return {}

        selected = {}
        for name, index in self.SQUAT_LANDMARKS.items():
            if index >= len(landmarks):
                selected[name] = None
                continue

            landmark = landmarks[index]

            selected[name] = {
                "x": landmark.x,
                "y": landmark.y,
                "z": landmark.z,
                "visibility": getattr(
                    landmark,
                    "visibility",
                    1.0
                ),
                "source": "detected",
            }
        return selected

    def filter_squat_landmarks(self, landmarks):
        filtered = {}

        for name, landmark in landmarks.items():
            if landmark is None:
                filtered[name] = None
                continue

            visibility = landmark["visibility"]

            if visibility < self.visibility_threshold:
                filtered[name] = None
            else:
                filtered[name] = landmark

        return filtered

    def handle_missing_landmarks(self, landmarks):
        processed = {}

        for name, landmark in landmarks.items():
            if landmark is not None:
                # Update previous valid landmark
                self.previous_landmarks[name] = landmark
                self.missing_counts[name] = 0

                processed[name] = landmark

            else:
                missing_count = self.missing_counts.get(
                    name, 0
                ) + 1

                self.missing_counts[name] = missing_count

                previous = self.previous_landmarks.get(name)

                if (
                    previous is not None
                    and missing_count <= self.max_missing_frames
                ):

                    processed[name] = {
                        "x": previous["x"],
                        "y": previous["y"],
                        "z": previous["z"],
                        "visibility": previous["visibility"],
                        "source": "estimated",
                    }

                else:
                    processed[name] = None

        return processed

    def validate_squat_landmarks(self, landmarks):
        status = {}

        for group, keypoints in self.REQUIRED_GROUPS.items():
            status[group] = all(
                landmarks.get(point) is not None
                and landmarks[point].get("source") == "detected"
                for point in keypoints
            )

        status["is_valid"] = all(status.values())

        return status

    def preprocess_squat(self, landmarks):
        selected = self.select_squat_landmarks(landmarks)
        filtered = self.filter_squat_landmarks(selected)
        processed = self.handle_missing_landmarks(filtered)
        validation = self.validate_squat_landmarks(processed)

        return {
            "landmarks": processed,
            "validation": validation,
            "is_valid": validation["is_valid"],
        }

    def get_squat_connections(self):
        return self.SQUAT_CONNECTIONS

    # --------------------------------------------------
    # 7. RESET TEMPORAL DATA
    # --------------------------------------------------

    def reset(self):
        self.previous_landmarks.clear()
        self.missing_counts.clear()
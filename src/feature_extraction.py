import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

EPS = 1e-9
MIN_RATIO_DENOM_SCALE = 0.05
DETECTED = "detected"
ESTIMATED = "estimated"
LOW_VISIBILITY = "low_visibility"
INVALID = "invalid"
DERIVED = "derived"

ACCEPTABLE_STATUSES: frozenset = frozenset({DETECTED, ESTIMATED})

SOURCE_PRIORITY = {
    DETECTED: 0,
    ESTIMATED: 1,
    LOW_VISIBILITY: 2,
    INVALID: 3,
}

# Check validity of a point (x, y) or (x, y, z)
def is_valid_point(p: Any) -> bool:
    return (
        isinstance(p, (tuple, list))
        and len(p) >= 2
        and p[0] is not None
        and p[1] is not None
        and math.isfinite(p[0])
        and math.isfinite(p[1])
    )

# Calculate the angle at point b formed by points a, b, and c
def angle_at(a: Tuple[float, float],
              b: Tuple[float, float],
              c: Tuple[float, float]) -> Optional[float]:
    if not (is_valid_point(a) and is_valid_point(b) and is_valid_point(c)):
        return None
    ba_x, ba_y = a[0] - b[0], a[1] - b[1]
    bc_x, bc_y = c[0] - b[0], c[1] - b[1]
    mag_ba = math.hypot(ba_x, ba_y)
    mag_bc = math.hypot(bc_x, bc_y)
    if mag_ba < EPS or mag_bc < EPS:
        return None
    cos_v = (ba_x * bc_x + ba_y * bc_y) / (mag_ba * mag_bc)
    cos_v = max(-1.0, min(1.0, cos_v))
    return math.degrees(math.acos(cos_v))


def summarize_statuses(items: List[str]) -> Dict[str, bool]:
    return {
        "all_detected": bool(items) and all(s == DETECTED for s in items),
        "has_estimated": any(s == ESTIMATED for s in items),
        "has_low_visibility": any(s == LOW_VISIBILITY for s in items),
        "has_invalid": any(s == INVALID for s in items),
    }

# Estimate the acceptable of a feature
def build_feature_mask(feature_status: Dict[str, str]) -> Dict[str, bool]:
    return {
        name: status in ACCEPTABLE_STATUSES
        for name, status in feature_status.items()
        if status != DERIVED
    }


class FeatureExtractor:
    ANGLE_FEATURES = {
        "left_knee_angle":   ("left_hip",       "left_knee",   "left_ankle"),
        "right_knee_angle":  ("right_hip",      "right_knee",  "right_ankle"),
        "left_hip_angle":    ("left_shoulder",  "left_hip",    "left_knee"),
        "right_hip_angle":   ("right_shoulder", "right_hip",   "right_knee"),
        "left_ankle_angle":  ("left_knee",      "left_ankle",  "left_foot_index"),
        "right_ankle_angle": ("right_knee",     "right_ankle", "right_foot_index"),
    }

    MIDPOINT_FEATURES = {
        "hip_center":      ("left_hip",      "right_hip"),
        "knee_center":     ("left_knee",     "right_knee"),
        "shoulder_center": ("left_shoulder", "right_shoulder"),
    }

    SYMMETRY_PAIRS = {
        "knee_angle_diff":  ("left_knee_angle",  "right_knee_angle"),
        "hip_angle_diff":   ("left_hip_angle",   "right_hip_angle"),
        "ankle_angle_diff": ("left_ankle_angle", "right_ankle_angle"),
    }

    DISTANCE_FEATURES = {
        "ankle_distance": ("left_ankle",      "right_ankle"),
        "knee_distance":  ("left_knee",       "right_knee"),
        "heel_distance":  ("left_heel",       "right_heel"),
        "foot_distance":  ("left_foot_index", "right_foot_index"),
    }

    DISTANCE_RATIO_FEATURES = {
        "stance_shoulder_ratio": (
            ("left_ankle", "right_ankle"),
            ("left_shoulder", "right_shoulder"),
        ),
        "knee_ankle_ratio": (
            ("left_knee", "right_knee"),
            ("left_ankle", "right_ankle"),
        ),
    }

    DEFAULT_REQUIRED_FEATURES = [
        "left_knee_angle", "right_knee_angle",
        "left_hip_angle", "right_hip_angle",
        "trunk_inclination",
    ]

    def __init__(self,
                 keep_keypoints: bool = True,
                 min_visibility: Optional[float] = None,
                 acceptable_statuses: Optional[Iterable[str]] = None,
                 required_features: Optional[List[str]] = None):
        self.keep_keypoints = keep_keypoints

        if min_visibility is not None and not (
            isinstance(min_visibility, (int, float))
            and math.isfinite(float(min_visibility))
            and 0.0 <= float(min_visibility) <= 1.0
        ):
            raise ValueError("min_visibility must be None or a number in [0, 1]")
        self.min_visibility = (
            float(min_visibility) if min_visibility is not None else None
        )

        self.acceptable_statuses: frozenset = frozenset(
            acceptable_statuses or ACCEPTABLE_STATUSES
        )
        self.required_features: List[str] = list(
            required_features or self.DEFAULT_REQUIRED_FEATURES
        )

    # Return a list of feature names that are required for analysis
    @classmethod
    def feature_names(cls) -> List[str]:
        names: List[str] = list(cls.ANGLE_FEATURES.keys())
        for mp_name in cls.MIDPOINT_FEATURES:
            names.extend([f"{mp_name}_x", f"{mp_name}_y"])
        names.append("trunk_inclination")
        names.extend(cls.SYMMETRY_PAIRS.keys())
        names.extend(cls.DISTANCE_FEATURES.keys())
        names.extend(cls.DISTANCE_RATIO_FEATURES.keys())
        return names

    def extract(self,
                processed: Dict[str, Any],
                video_id: Optional[str] = None,
                frame_idx: Optional[int] = None,
                timestamp: Optional[float] = None,
                frame_size: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
        landmarks = processed.get("landmarks", {}) or {}

        features: Dict[str, Optional[float]] = {}
        status: Dict[str, str] = {}

        for feat_name, (a, b, c) in self.ANGLE_FEATURES.items():
            value, src = self.compute_angle(landmarks, a, b, c, frame_size)
            features[feat_name] = value
            status[feat_name] = src

        trunk, trunk_src = self.compute_trunk_inclination(landmarks, frame_size)
        features["trunk_inclination"] = trunk
        status["trunk_inclination"] = trunk_src

        for feat_name, (a_name, b_name) in self.SYMMETRY_PAIRS.items():
            a_val = features.get(a_name)
            b_val = features.get(b_name)
            a_status = status.get(a_name, INVALID)
            b_status = status.get(b_name, INVALID)
            if (a_val is None or b_val is None
                    or a_status not in self.acceptable_statuses
                    or b_status not in self.acceptable_statuses):
                features[feat_name] = None
                status[feat_name] = INVALID
            else:
                features[feat_name] = abs(a_val - b_val)
                status[feat_name] = self.combine_sources([a_status, b_status])

        positions, position_origin = self.compute_positions(landmarks, frame_size)
        for feat_name in self.MIDPOINT_FEATURES:
            pt, src = positions.get(feat_name, (None, INVALID))
            if pt is None:
                features[f"{feat_name}_x"] = None
                features[f"{feat_name}_y"] = None
                status[f"{feat_name}_x"] = INVALID
                status[f"{feat_name}_y"] = INVALID
            else:
                features[f"{feat_name}_x"] = pt[0]
                features[f"{feat_name}_y"] = pt[1]
                status[f"{feat_name}_x"] = src
                status[f"{feat_name}_y"] = src

        distances = self.compute_distances(landmarks, frame_size)
        for feat_name in self.DISTANCE_FEATURES:
            val, src = distances.get(feat_name, (None, INVALID))
            features[feat_name] = val
            status[feat_name] = src

        distance_ratios = self.compute_distance_ratios(landmarks, frame_size)
        for feat_name in self.DISTANCE_RATIO_FEATURES:
            val, src = distance_ratios.get(feat_name, (None, INVALID))
            features[feat_name] = val
            status[feat_name] = src

        is_usable = all(
            status.get(f) in self.acceptable_statuses
            for f in self.required_features
        )

        required_set = set(self.required_features)
        required_statuses = [
            status[f] for f in self.required_features if f in status
        ]
        aux_statuses = [
            s for f, s in status.items() if f not in required_set
        ]

        quality = summarize_statuses(list(status.values()))
        quality_required = summarize_statuses(required_statuses)
        quality_auxiliary = summarize_statuses(aux_statuses)

        result: Dict[str, Any] = {
            "video_id": video_id,
            "frame_idx": frame_idx,
            "timestamp": timestamp,
            "angle_unit": "degree",
            "position_space": (
                "body_relative" if position_origin else "unavailable"
            ),
            "position_origin": position_origin,
            "features": features,
            "feature_status": status,
            "frame_valid": bool(processed.get("is_valid", False)),
            "is_usable": is_usable,
            "features_complete": all(v is not None for v in features.values()),
            "quality": quality,
            "quality_required": quality_required,
            "quality_auxiliary": quality_auxiliary,
        }
        if self.keep_keypoints:
            result["keypoints"] = self.snapshot_keypoints(landmarks)
        return result

    def get_point(self,
                   landmarks: Dict[str, Any],
                   name: str,
                   frame_size: Optional[Tuple[int, int]]
                   ) -> Tuple[Optional[Tuple[float, float]], str]:
        lm = landmarks.get(name)
        if lm is None:
            return None, INVALID

        try:
            x = float(lm.get("x"))
            y = float(lm.get("y"))
        except (TypeError, ValueError):
            return None, INVALID

        if not (math.isfinite(x) and math.isfinite(y)):
            return None, INVALID

        src = lm.get("source", DETECTED)
        if src not in (DETECTED, ESTIMATED):
            return None, INVALID

        if self.min_visibility is not None:
            try:
                vis = float(lm.get("visibility", 1.0))
            except (TypeError, ValueError):
                vis = 0.0
            if not math.isfinite(vis) or vis < self.min_visibility:
                src = LOW_VISIBILITY

        if frame_size is not None:
            try:
                w, h = frame_size
                w = float(w)
                h = float(h)
            except (TypeError, ValueError):
                return None, INVALID
            if not (math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0):
                return None, INVALID
            return (x * w, y * h), src

        return (x, y), src

    def is_acceptable(self, status: str) -> bool:
        return status in self.acceptable_statuses

    @staticmethod
    def combine_sources(sources: List[str]) -> str:
        return max(sources, key=lambda s: SOURCE_PRIORITY.get(s, 99))

    def compute_angle(self,
                       landmarks: Dict[str, Any],
                       a_name: str, b_name: str, c_name: str,
                       frame_size: Optional[Tuple[int, int]]
                       ) -> Tuple[Optional[float], str]:
        a, a_src = self.get_point(landmarks, a_name, frame_size)
        b, b_src = self.get_point(landmarks, b_name, frame_size)
        c, c_src = self.get_point(landmarks, c_name, frame_size)

        src = self.combine_sources([a_src, b_src, c_src])
        if (src not in self.acceptable_statuses
                or a is None or b is None or c is None):
            return None, INVALID

        angle = angle_at(a, b, c)
        if angle is None:
            return None, INVALID
        return angle, src

    def compute_midpoint(self,
                          landmarks: Dict[str, Any],
                          a_name: str, b_name: str,
                          frame_size: Optional[Tuple[int, int]]
                          ) -> Tuple[Optional[Tuple[float, float]], str]:
        a, a_src = self.get_point(landmarks, a_name, frame_size)
        b, b_src = self.get_point(landmarks, b_name, frame_size)

        src = self.combine_sources([a_src, b_src])
        if (src not in self.acceptable_statuses
                or a is None or b is None):
            return None, INVALID

        return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0), src

    def compute_trunk_inclination(self,
                                   landmarks: Dict[str, Any],
                                   frame_size: Optional[Tuple[int, int]]
                                   ) -> Tuple[Optional[float], str]:
        shoulder_c, s_src = self.compute_midpoint(
            landmarks, "left_shoulder", "right_shoulder", frame_size
        )
        hip_c, h_src = self.compute_midpoint(
            landmarks, "left_hip", "right_hip", frame_size
        )

        src = self.combine_sources([s_src, h_src])
        if (src not in self.acceptable_statuses
                or shoulder_c is None or hip_c is None):
            return None, INVALID

        dx = shoulder_c[0] - hip_c[0]
        dy = shoulder_c[1] - hip_c[1]

        if abs(dx) < EPS and abs(dy) < EPS:
            return None, INVALID

        return math.degrees(math.atan2(dx, -dy)), src

    def compute_body_scale(self,
                            landmarks: Dict[str, Any],
                            frame_size: Optional[Tuple[int, int]]
                            ) -> Optional[float]:
        lengths: List[float] = []
        for side in ("left", "right"):
            hip, hs = self.get_point(landmarks, f"{side}_hip", frame_size)
            knee, ks = self.get_point(landmarks, f"{side}_knee", frame_size)
            ankle, as_ = self.get_point(landmarks, f"{side}_ankle", frame_size)

            if (hip and knee and self.is_acceptable(hs)
                    and self.is_acceptable(ks)):
                lengths.append(math.hypot(hip[0] - knee[0], hip[1] - knee[1]))
            if (knee and ankle and self.is_acceptable(ks)
                    and self.is_acceptable(as_)):
                lengths.append(math.hypot(knee[0] - ankle[0], knee[1] - ankle[1]))

        lengths = [l for l in lengths if l > EPS]
        if not lengths:
            return None
        return sum(lengths) / len(lengths)

    def compute_positions(self,
                           landmarks: Dict[str, Any],
                           frame_size: Optional[Tuple[int, int]]
                           ) -> Tuple[Dict[str, Tuple[Optional[Tuple[float, float]], str]],
                                      Optional[str]]:
        empty = {name: (None, INVALID) for name in self.MIDPOINT_FEATURES}

        left_ankle, la_s = self.get_point(landmarks, "left_ankle", frame_size)
        right_ankle, ra_s = self.get_point(landmarks, "right_ankle", frame_size)

        origin: Optional[Tuple[float, float]] = None
        origin_kind: Optional[str] = None
        origin_src = INVALID

        if (left_ankle and right_ankle
                and self.is_acceptable(la_s) and self.is_acceptable(ra_s)):
            origin = ((left_ankle[0] + right_ankle[0]) / 2.0,
                      (left_ankle[1] + right_ankle[1]) / 2.0)
            origin_kind = "ankle_center"
            origin_src = self.combine_sources([la_s, ra_s])
        else:
            left_hip, lh_s = self.get_point(landmarks, "left_hip", frame_size)
            right_hip, rh_s = self.get_point(landmarks, "right_hip", frame_size)
            if (left_hip and right_hip
                    and self.is_acceptable(lh_s) and self.is_acceptable(rh_s)):
                origin = ((left_hip[0] + right_hip[0]) / 2.0,
                          (left_hip[1] + right_hip[1]) / 2.0)
                origin_kind = "hip_center"
                origin_src = self.combine_sources([lh_s, rh_s])

        if origin is None:
            return empty, None

        scale = self.compute_body_scale(landmarks, frame_size)
        if scale is None:
            return empty, origin_kind

        positions: Dict[str, Tuple[Optional[Tuple[float, float]], str]] = {}
        for feat_name, (a_name, b_name) in self.MIDPOINT_FEATURES.items():
            mid, mid_src = self.compute_midpoint(landmarks, a_name, b_name, frame_size)
            if mid is None or not self.is_acceptable(mid_src):
                positions[feat_name] = (None, INVALID)
                continue
            positions[feat_name] = (
                ((mid[0] - origin[0]) / scale,
                 (mid[1] - origin[1]) / scale),
                self.combine_sources([mid_src, origin_src]),
            )
        return positions, origin_kind

    def compute_pair_distance(self,
                              landmarks: Dict[str, Any],
                              a_name: str, b_name: str,
                              frame_size: Optional[Tuple[int, int]]
                              ) -> Tuple[Optional[float], str]:
        a, a_src = self.get_point(landmarks, a_name, frame_size)
        b, b_src = self.get_point(landmarks, b_name, frame_size)

        src = self.combine_sources([a_src, b_src])
        if (src not in self.acceptable_statuses
                or a is None or b is None):
            return None, INVALID

        dist = math.hypot(a[0] - b[0], a[1] - b[1])
        if not math.isfinite(dist):
            return None, INVALID
        return dist, src

    def compute_distances(self,
                          landmarks: Dict[str, Any],
                          frame_size: Optional[Tuple[int, int]]
                          ) -> Dict[str, Tuple[Optional[float], str]]:
        empty = {name: (None, INVALID) for name in self.DISTANCE_FEATURES}
        scale = self.compute_body_scale(landmarks, frame_size)
        if scale is None or scale <= EPS:
            return empty

        results: Dict[str, Tuple[Optional[float], str]] = {}
        for feat_name, (a_name, b_name) in self.DISTANCE_FEATURES.items():
            dist, src = self.compute_pair_distance(
                landmarks, a_name, b_name, frame_size
            )
            if dist is None or not self.is_acceptable(src):
                results[feat_name] = (None, INVALID)
                continue
            results[feat_name] = (dist / scale, src)
        return results

    def compute_distance_ratios(self,
                                landmarks: Dict[str, Any],
                                frame_size: Optional[Tuple[int, int]]
                                ) -> Dict[str, Tuple[Optional[float], str]]:
        scale = self.compute_body_scale(landmarks, frame_size)
        min_denom = (
            MIN_RATIO_DENOM_SCALE * scale
            if (scale is not None and scale > EPS)
            else EPS
        )

        results: Dict[str, Tuple[Optional[float], str]] = {}
        for feat_name, (num_pair, den_pair) in self.DISTANCE_RATIO_FEATURES.items():
            num_dist, num_src = self.compute_pair_distance(
                landmarks, num_pair[0], num_pair[1], frame_size
            )
            den_dist, den_src = self.compute_pair_distance(
                landmarks, den_pair[0], den_pair[1], frame_size
            )
            src = self.combine_sources([num_src, den_src])
            if (src not in self.acceptable_statuses
                    or num_dist is None or den_dist is None
                    or den_dist < min_denom):
                results[feat_name] = (None, INVALID)
                continue
            results[feat_name] = (num_dist / den_dist, src)
        return results

    @staticmethod
    def snapshot_keypoints(landmarks: Dict[str, Any]) -> Dict[str, Any]:
        snap: Dict[str, Any] = {}
        for name, lm in landmarks.items():
            if lm is None:
                snap[name] = None
            else:
                snap[name] = {
                    "x": lm.get("x"), "y": lm.get("y"), "z": lm.get("z"),
                    "visibility": lm.get("visibility"),
                    "source": lm.get("source"),
                }
        return snap


class TemporalFeatureDeriver:
    DEFAULT_FEATURES = [
        "left_knee_angle", "right_knee_angle",
        "left_hip_angle", "right_hip_angle",
        "left_ankle_angle", "right_ankle_angle",
    ]

    def __init__(self,
                 feature_names: Optional[List[str]] = None,
                 max_gap_s: float = 0.25,
                 acceptable_statuses: Optional[Iterable[str]] = None):
        try:
            max_gap = float(max_gap_s)
        except (TypeError, ValueError):
            raise ValueError("max_gap_s must be a number > 0")
        if not (math.isfinite(max_gap) and max_gap > 0.0):
            raise ValueError("max_gap_s must be a finite number > 0")

        self.feature_names = (
            list(feature_names) if feature_names else list(self.DEFAULT_FEATURES)
        )
        self.max_gap_s = max_gap
        self.acceptable_statuses: frozenset = frozenset(
            acceptable_statuses or ACCEPTABLE_STATUSES
        )
        self.reset()

    def reset(self) -> None:
        self._prev_value: Dict[str, float] = {}
        self._prev_ts: Dict[str, float] = {}
        self._prev_velocity: Dict[str, float] = {}
        self._prev_velocity_ts: Dict[str, float] = {}

    def reset_video(self) -> None:
        self.reset()

    def reset_feature(self, name: str) -> None:
        self._prev_value.pop(name, None)
        self._prev_ts.pop(name, None)
        self._prev_velocity.pop(name, None)
        self._prev_velocity_ts.pop(name, None)

    def update(self,
               frame_features: Dict[str, Any],
               timestamp_s: Optional[float]) -> Dict[str, Any]:
        features = frame_features.get("features", {}) or {}
        status_map = frame_features.get("feature_status", {}) or {}

        ts_valid: Optional[float] = None
        if timestamp_s is not None:
            try:
                ts_valid = float(timestamp_s)
            except (TypeError, ValueError):
                ts_valid = None
            if ts_valid is not None and not math.isfinite(ts_valid):
                ts_valid = None

        result: Dict[str, Any] = {}

        for name in self.feature_names:
            raw = features.get(name)
            value: Optional[float] = None
            if raw is not None:
                try:
                    cand = float(raw)
                except (TypeError, ValueError):
                    cand = None
                if cand is not None and math.isfinite(cand):
                    value = cand

            status = status_map.get(name, INVALID)
            acceptable_now = (
                value is not None
                and ts_valid is not None
                and status in self.acceptable_statuses
            )

            velocity: Optional[float] = None
            acceleration: Optional[float] = None
            velocity_ts: Optional[float] = None

            if acceptable_now:
                prev_value = self._prev_value.get(name)
                prev_ts = self._prev_ts.get(name)
                prev_velocity = self._prev_velocity.get(name)
                prev_velocity_ts = self._prev_velocity_ts.get(name)

                if prev_value is not None and prev_ts is not None:
                    dt = ts_valid - prev_ts
                    if EPS < dt <= self.max_gap_s:
                        velocity = (value - prev_value) / dt
                        velocity_ts = (prev_ts + ts_valid) / 2.0
                        if prev_velocity is not None and prev_velocity_ts is not None:
                            dvt = velocity_ts - prev_velocity_ts
                            if dvt > EPS:
                                acceleration = (velocity - prev_velocity) / dvt

                self._prev_value[name] = value
                self._prev_ts[name] = ts_valid
                if velocity is not None:
                    self._prev_velocity[name] = velocity
                    self._prev_velocity_ts[name] = velocity_ts
                else:
                    self._prev_velocity.pop(name, None)
                    self._prev_velocity_ts.pop(name, None)
            else:
                self.reset_feature(name)

            result[f"{name}_velocity"] = velocity
            result[f"{name}_acceleration"] = acceleration
            result[f"{name}_velocity_status"] = (
                DERIVED if velocity is not None else INVALID
            )
            result[f"{name}_acceleration_status"] = (
                DERIVED if acceleration is not None else INVALID
            )

        return result
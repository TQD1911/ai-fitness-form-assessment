import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.feature_extraction import FeatureExtractor, TemporalFeatureDeriver
from src.pose_estimation import PoseEstimator
from src.preprocessing import PosePreprocessor

DRIVE_SQUAT_DIR = Path("/content/drive/MyDrive/ai-fitness-form-assessment/squat")
LABELS_JSON_PATH = DRIVE_SQUAT_DIR / "squat_labels_clean.json"
VIDEOS_DIR = DRIVE_SQUAT_DIR / "videos"
OUTPUT_DIR = DRIVE_SQUAT_DIR / "features"

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "pose_landmarker_full.task"
)

VISIBILITY_THRESHOLD = 0.5
MAX_MISSING_FRAMES = 3
TARGET_FPS: Optional[float] = 30.0
CHECKPOINT_EVERY = 200
LIMIT: Optional[int] = None

SQUAT_LABELS = [
    "squats - 90 degrees",
    "squats - back not straight",
    "squats - hold",
    "squats - insufficient",
    "squats - knees over toes",
    "squats - narrow",
    "squats - no obvious issue",
    "squats - over 90 degrees",
    "squats - plie",
    "squats - shallow",
    "squats - shoulder-width",
    "squats - wide",
]


def get_all_feature_names(
    extractor: FeatureExtractor,
    temporal: TemporalFeatureDeriver,
) -> List[str]:
    names = list(extractor.feature_names())
    for feat in temporal.feature_names:
        names.append(f"{feat}_velocity")
        names.append(f"{feat}_acceleration")
    return names

def encode_multilabel(
    item_labels: List[str],
    label_to_idx: Dict[str, int],
) -> np.ndarray:
    vec = np.zeros(len(label_to_idx), dtype=np.float32)
    for lbl in item_labels:
        idx = label_to_idx.get(lbl)
        if idx is not None:
            vec[idx] = 1.0
    return vec

def preprocess_empty_frame(preprocessor: PosePreprocessor) -> Dict[str, Any]:
    empty_landmarks = {name: None for name in preprocessor.SQUAT_LANDMARKS}
    processed_lms = preprocessor.handle_missing_landmarks(empty_landmarks)
    validation = preprocessor.validate_squat_landmarks(processed_lms)
    return {
        "landmarks": processed_lms,
        "validation": validation,
        "is_valid": validation["is_valid"],
    }

def extract_single_video(
    video_path: Path,
    estimator: PoseEstimator,
    preprocessor: PosePreprocessor,
    extractor: FeatureExtractor,
    temporal: TemporalFeatureDeriver,
    static_names: List[str],
    temporal_base_names: List[str],
    video_base_ts_ms: int,
    target_fps: Optional[float] = 30.0,
) -> Tuple[Optional[Dict[str, Any]], int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, video_base_ts_ms

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    preprocessor.reset()
    temporal.reset_video()

    downsample = bool(target_fps and target_fps > 0 and fps > target_fps * 1.02)
    sample_step_s = (1.0 / float(target_fps)) if downsample else 0.0
    half_frame_s = 0.5 / fps
    next_sample_s = 0.0

    rows: List[List[float]] = []
    timestamps_s: List[float] = []
    usable_flags: List[bool] = []

    frame_idx = 0
    prev_local_ts_ms = -1
    last_mp_ts_ms = video_base_ts_ms

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            local_ts_ms = max(
                int(round(frame_idx * 1000.0 / fps)),
                prev_local_ts_ms + 1,
            )
            prev_local_ts_ms = local_ts_ms
            local_ts_s = local_ts_ms / 1000.0
            frame_idx += 1

            if downsample:
                if local_ts_s + half_frame_s < next_sample_s:
                    continue
                while next_sample_s <= local_ts_s + half_frame_s:
                    next_sample_s += sample_step_s

            mp_ts_ms = video_base_ts_ms + local_ts_ms
            last_mp_ts_ms = mp_ts_ms

            pose_res = estimator.detect_pose(frame, timestamp=mp_ts_ms)
            if pose_res.pose_landmarks:
                processed = preprocessor.preprocess_squat(
                    pose_res.pose_landmarks[0]
                )
            else:
                processed = preprocess_empty_frame(preprocessor)

            feat_out = extractor.extract(
                processed,
                video_id=video_path.stem,
                frame_idx=frame_idx - 1,
                timestamp=local_ts_s,
                frame_size=(width, height),
            )
            temp_out = temporal.update(feat_out, timestamp_s=local_ts_s)

            feat_map = feat_out["features"]
            vec: List[float] = []
            for name in static_names:
                val = feat_map.get(name)
                vec.append(float(val) if val is not None else np.nan)
            for name in temporal_base_names:
                vel = temp_out.get(f"{name}_velocity")
                acc = temp_out.get(f"{name}_acceleration")
                vec.append(float(vel) if vel is not None else np.nan)
                vec.append(float(acc) if acc is not None else np.nan)

            rows.append(vec)
            timestamps_s.append(local_ts_s)
            usable_flags.append(bool(feat_out["is_usable"]))
    finally:
        cap.release()

    next_base_ts_ms = (
        last_mp_ts_ms + 10_000
        if last_mp_ts_ms > video_base_ts_ms
        else video_base_ts_ms + 10_000
    )

    if not rows:
        return None, next_base_ts_ms

    effective_fps = float(target_fps) if downsample else fps
    return {
        "video_id": video_path.stem,
        "fps": np.float32(effective_fps),
        "features": np.asarray(rows, dtype=np.float32),
        "timestamps": np.asarray(timestamps_s, dtype=np.float32),
        "usable_mask": np.asarray(usable_flags, dtype=bool),
    }, next_base_ts_ms


def save_chunk(
    chunk_path: Path,
    records: List[Dict[str, Any]],
    num_features: int,
    num_labels: int,
) -> None:
    if records:
        features = np.concatenate([r["features"] for r in records], axis=0)
        timestamps = np.concatenate([r["timestamps"] for r in records], axis=0)
        usable_mask = np.concatenate([r["usable_mask"] for r in records], axis=0)
        lengths = np.asarray([len(r["features"]) for r in records], dtype=np.int64)
        labels = np.stack([r["label_vec"] for r in records], axis=0)
        splits = np.asarray([r["split"] for r in records], dtype="U16")
        video_ids = np.asarray([r["video_id"] for r in records], dtype="U64")
        fps = np.asarray([r["fps"] for r in records], dtype=np.float32)
    else:
        features = np.empty((0, num_features), dtype=np.float32)
        timestamps = np.empty((0,), dtype=np.float32)
        usable_mask = np.empty((0,), dtype=bool)
        lengths = np.empty((0,), dtype=np.int64)
        labels = np.empty((0, num_labels), dtype=np.float32)
        splits = np.empty((0,), dtype="U16")
        video_ids = np.empty((0,), dtype="U64")
        fps = np.empty((0,), dtype=np.float32)

    np.savez_compressed(
        chunk_path,
        features=features,
        timestamps=timestamps,
        usable_mask=usable_mask,
        lengths=lengths,
        labels=labels,
        splits=splits,
        video_ids=video_ids,
        fps=fps,
    )


def merge_chunks(
    chunk_paths: List[Path],
    output_npz: Path,
    meta_json: Path,
    feature_names: List[str],
    label_names: List[str],
    target_fps: Optional[float],
    skipped_videos: List[str],
) -> None:
    all_features, all_timestamps, all_usable = [], [], []
    all_lengths, all_labels, all_splits, all_ids, all_fps = [], [], [], [], []

    for cp in chunk_paths:
        with np.load(cp, allow_pickle=False) as data:
            all_features.append(data["features"])
            all_timestamps.append(data["timestamps"])
            all_usable.append(data["usable_mask"])
            all_lengths.append(data["lengths"])
            all_labels.append(data["labels"])
            all_splits.append(data["splits"])
            all_ids.append(data["video_ids"])
            all_fps.append(data["fps"])

    features = np.concatenate(all_features, axis=0)
    timestamps = np.concatenate(all_timestamps, axis=0)
    usable_mask = np.concatenate(all_usable, axis=0)
    lengths = np.concatenate(all_lengths, axis=0)
    offsets = np.concatenate(
        [np.zeros(1, dtype=np.int64), np.cumsum(lengths, dtype=np.int64)]
    )
    labels = np.concatenate(all_labels, axis=0)
    splits = np.concatenate(all_splits, axis=0)
    video_ids = np.concatenate(all_ids, axis=0)
    fps = np.concatenate(all_fps, axis=0)

    np.savez_compressed(
        output_npz,
        features=features,
        timestamps=timestamps,
        usable_mask=usable_mask,
        offsets=offsets,
        labels=labels,
        splits=splits,
        video_ids=video_ids,
        fps=fps,
    )

    unique_splits, split_counts = np.unique(splits, return_counts=True)
    meta = {
        "num_videos": int(len(video_ids)),
        "total_frames": int(len(features)),
        "num_features": len(feature_names),
        "num_labels": len(label_names),
        "target_fps": target_fps,
        "splits": {
            str(k): int(v) for k, v in zip(unique_splits, split_counts)
        },
        "feature_names": feature_names,
        "label_names": label_names,
        "skipped_videos": skipped_videos,
    }
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def main() -> None:
    with open(LABELS_JSON_PATH, "r", encoding="utf-8") as f:
        items = json.load(f)

    if LIMIT is not None and LIMIT > 0:
        items = items[:LIMIT]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    chunks_dir = OUTPUT_DIR / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = PosePreprocessor(
        visibility_threshold=VISIBILITY_THRESHOLD,
        max_missing_frames=MAX_MISSING_FRAMES,
    )
    extractor = FeatureExtractor(keep_keypoints=False)
    temporal = TemporalFeatureDeriver()

    static_names = extractor.feature_names()
    temporal_base_names = list(temporal.feature_names)
    all_feature_names = get_all_feature_names(extractor, temporal)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(SQUAT_LABELS)}

    chunk_size = max(1, int(CHECKPOINT_EVERY))
    total_videos = len(items)
    num_chunks = (total_videos + chunk_size - 1) // chunk_size

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    print(f"Total videos to process : {total_videos} ({num_chunks} chunks)")
    print(f"Features per frame      : {len(all_feature_names)}")
    print(f"Output directory        : {OUTPUT_DIR}")

    chunk_paths: List[Path] = []
    skipped_videos: List[str] = []
    estimator: Optional[PoseEstimator] = None
    video_base_ts_ms = 0
    t_start = time.perf_counter()

    fps_tag = (
        f"{TARGET_FPS:g}fps"
        if (TARGET_FPS and TARGET_FPS > 0)
        else "native"
    )

    try:
        for chunk_idx in range(num_chunks):
            start_i = chunk_idx * chunk_size
            end_i = min(start_i + chunk_size, total_videos)
            chunk_path = (
                chunks_dir / f"chunk_{fps_tag}_{start_i:05d}_{end_i:05d}.npz"
            )
            chunk_paths.append(chunk_path)

            if chunk_path.exists():
                print(
                    f"[Chunk {chunk_idx + 1}/{num_chunks}] "
                    f"Already exists ({start_i}..{end_i - 1}), skipping."
                )
                continue

            if estimator is None:
                estimator = PoseEstimator(
                    model_path=MODEL_PATH,
                    mode="VIDEO",
                )

            batch_items = items[start_i:end_i]
            iterator = (
                tqdm(
                    batch_items,
                    desc=f"Chunk {chunk_idx + 1}/{num_chunks}",
                    unit="vid",
                )
                if tqdm is not None
                else batch_items
            )

            records: List[Dict[str, Any]] = []
            for item in iterator:
                video_name = Path(item["video_path"]).name
                video_file = VIDEOS_DIR / video_name
                if not video_file.exists():
                    skipped_videos.append(video_name)
                    continue

                extracted, video_base_ts_ms = extract_single_video(
                    video_path=video_file,
                    estimator=estimator,
                    preprocessor=preprocessor,
                    extractor=extractor,
                    temporal=temporal,
                    static_names=static_names,
                    temporal_base_names=temporal_base_names,
                    video_base_ts_ms=video_base_ts_ms,
                    target_fps=TARGET_FPS,
                )
                if extracted is None:
                    skipped_videos.append(video_name)
                    continue

                extracted["label_vec"] = encode_multilabel(
                    item.get("labels", []),
                    label_to_idx,
                )
                extracted["split"] = str(item.get("split", "train"))
                records.append(extracted)

            save_chunk(
                chunk_path=chunk_path,
                records=records,
                num_features=len(all_feature_names),
                num_labels=len(SQUAT_LABELS),
            )
            elapsed = time.perf_counter() - t_start
            print(
                f"[Chunk {chunk_idx + 1}/{num_chunks}] Saved {len(records)} videos "
                f"-> {chunk_path.name} ({elapsed / 60.0:.1f} min)"
            )
    finally:
        if estimator is not None:
            estimator.close()

    output_npz = OUTPUT_DIR / "squat_features.npz"
    meta_json = OUTPUT_DIR / "squat_features_meta.json"
    merge_chunks(
        chunk_paths=chunk_paths,
        output_npz=output_npz,
        meta_json=meta_json,
        feature_names=all_feature_names,
        label_names=SQUAT_LABELS,
        target_fps=TARGET_FPS,
        skipped_videos=skipped_videos,
    )

    total_min = (time.perf_counter() - t_start) / 60.0
    print("-" * 50)
    print(f"Feature extraction completed in {total_min:.2f} min!")
    print(f" - Features file : {output_npz}")
    print(f" - Metadata file : {meta_json}")
    if skipped_videos:
        print(
            f" - Skipped/missing videos ({len(skipped_videos)}): "
            f"{skipped_videos[:10]}"
        )


if __name__ == "__main__":
    main()

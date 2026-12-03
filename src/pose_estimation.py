import mediapipe as mp
import cv2

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode
class PoseEstimator:
    def __init__(self, model_path, mode="VIDEO", callback=None):
        self.mode = RunningMode[mode.upper()]

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=self.mode,
            num_poses=1,
            result_callback=callback
        )   

        self.landmarker = PoseLandmarker.create_from_options(options)

    def detect_pose(self, frame, timestamp=None):

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB, 
            data=rgb_frame
        )

        if self.mode == RunningMode.IMAGE:
            return self.landmarker.detect(mp_image)
        elif self.mode == RunningMode.VIDEO:
            return self.landmarker.detect_for_video(mp_image, timestamp)
        elif self.mode == RunningMode.LIVE_STREAM:
            self.landmarker.detect_async(mp_image, timestamp)

    def close(self):
        self.landmarker.close()
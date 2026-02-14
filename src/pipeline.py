import time
from pathlib import Path

import cv2

from src.pose import ActivityRecognizer, PoseAnalyzer
from src.vision.face_mesh import FaceMeshDetector
from src.vision.blink import BlinkCounter, eye_aspect_ratio
from src.vision.head_pose import estimate_pose
from src.vision.attention import attention_score
from src.vision.age_gender import AgeGender
from src.vision.emotion import EmotionRecognizer


# MediaPipe indices for eyelids (simple set)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

# Run age/gender every N frames after first frame
AGE_GENDER_INTERVAL = 10
POSE_INTERVAL = 2
POSE_ANALYSIS_WIDTH = 512
DRAW_LANDMARKS = True


class Analyzer:
    def __init__(
        self,
        model_dir="assets/models",
        pose_interval=POSE_INTERVAL,
        pose_analysis_width=POSE_ANALYSIS_WIDTH,
        auto_download_pose_model=False,
    ):
        self.mesh = FaceMeshDetector()
        self.blinks = BlinkCounter()

        # Make model path robust even if Streamlit is launched from another folder
        project_root = Path(__file__).resolve().parents[1]
        model_path = Path(model_dir)
        if not model_path.is_absolute():
            model_path = (project_root / model_path).resolve()

        self.model_dir = str(model_path)
        self.age_gender = AgeGender(model_dir=self.model_dir)
        self.emotion = EmotionRecognizer(model_dir=self.model_dir)
        self.pose = PoseAnalyzer(
            model_dir=self.model_dir,
            analysis_width=pose_analysis_width,
            auto_download=auto_download_pose_model,
        )
        self.activity = ActivityRecognizer()
        self.pose_interval = max(1, int(pose_interval))
        self.last_pose_info = {
            "PoseStatus": self.pose.reason if not self.pose.ok else "No pose",
            "PoseConf": 0.0,
            "PoseLandmarks": [],
            "PoseBox": None,
            "PoseAngles": {},
            "PoseJoints": {},
            "PoseMotion": {},
        }
        self.last_pose_activity = {"Activity": "unknown", "ActivityConf": 0.0, "Posture": "unknown"}

        self.start_t = time.time()
        self.last_emotion = ("-", 0.0)
        self.last_emotion_status = self.emotion.reason
        self.last_age_gender = None
        self.frame_i = 0

    @staticmethod
    def _normalize_mode(mode):
        mode_str = str(mode or "face").strip().lower()
        if mode_str in {"pose", "posture", "pose analysis", "posture analysis", "body"}:
            return "pose"
        return "face"

    @staticmethod
    def _merge_pose_into_info(info, pose_info):
        for k in (
            "PoseStatus",
            "PoseConf",
            "PoseLandmarks",
            "PoseBox",
            "PoseAngles",
            "PoseJoints",
            "PoseMotion",
            "Activity",
            "ActivityConf",
            "Posture",
        ):
            if k in pose_info:
                info[k] = pose_info[k]

    def _analyze_pose(self, frame_bgr):
        should_run_pose = (self.frame_i == 1) or (self.frame_i % self.pose_interval == 0)
        if should_run_pose:
            self.last_pose_info = self.pose.analyze(frame_bgr)

        merged = dict(self.last_pose_info)
        self.last_pose_activity = self.activity.classify(merged)
        merged.update(self.last_pose_activity)
        return merged

    @staticmethod
    def _extract_face_crop(frame_bgr, pts):
        x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
        x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())

        # Small margin improves robustness for both age/gender and emotion.
        pad_x = int((x2 - x1) * 0.12)
        pad_y = int((y2 - y1) * 0.18)

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(frame_bgr.shape[1], x2 + pad_x)
        y2 = min(frame_bgr.shape[0], y2 + pad_y)

        if x2 <= x1 or y2 <= y1:
            return None, None

        face = frame_bgr[y1:y2, x1:x2]
        if face.size <= 0:
            return None, None

        return face, (x1, y1, x2, y2)

    def _analyze_face_only(self, frame_bgr):
        self.frame_i += 1
        pts = self.mesh.detect(frame_bgr)

        if pts is None:
            info = {
                "status": "No face",
                "AnalysisMode": "face",
                "Emotion": self.last_emotion[0],
                "EmotionConf": f"{self.last_emotion[1] * 100:.0f}%",
            }
            if self.last_emotion_status:
                info["EmotionStatus"] = self.last_emotion_status
            if not self.age_gender.ok:
                info["Age/Gender"] = f"model files not found at {self.model_dir}"
            elif self.last_age_gender:
                info["Gender"] = self.last_age_gender["gender"]
                info["Age"] = self.last_age_gender["age"]
            return frame_bgr, info

        # EAR blink
        l_eye = pts[LEFT_EYE]
        r_eye = pts[RIGHT_EYE]
        ear = (eye_aspect_ratio(l_eye) + eye_aspect_ratio(r_eye)) / 2.0
        blink_total = self.blinks.update(ear)

        # Pose
        pose = estimate_pose(pts, frame_bgr.shape)
        if pose:
            yaw, pitch, roll = pose["yaw"], pose["pitch"], pose["roll"]
        else:
            yaw, pitch, roll = 0.0, 0.0, 0.0

        # Attention
        att = attention_score(yaw, pitch, ear)

        face, face_box = self._extract_face_crop(frame_bgr, pts)

        # Emotion: ONNX model if available, otherwise heuristic fallback.
        emo = self.emotion.predict(face_bgr=face, pts=pts, ear=ear)
        self.last_emotion_status = emo.get("status", "")
        if emo.get("emotion") not in (None, "", "Unknown"):
            self.last_emotion = (emo["emotion"], float(emo["confidence"]))

        # Face crop for age/gender
        should_run_age_gender = (self.frame_i == 1) or (self.frame_i % AGE_GENDER_INTERVAL == 0)
        if self.age_gender.ok and should_run_age_gender and face is not None:
            pred = self.age_gender.predict(face)
            if pred:
                self.last_age_gender = pred

        # Blink rate per minute
        elapsed_min = max(1e-6, (time.time() - self.start_t) / 60.0)
        blink_rate = blink_total / elapsed_min

        info = {
            "EAR": f"{ear:.2f}",
            "Blinks": blink_total,
            "Blink/min": f"{blink_rate:.1f}",
            "Yaw": f"{yaw:.1f}",
            "Pitch": f"{pitch:.1f}",
            "Roll": f"{roll:.1f}",
            "Attention": f"{att}/100",
            "Emotion": self.last_emotion[0],
            "EmotionConf": f"{self.last_emotion[1] * 100:.0f}%",
            "AnalysisMode": "face",
        }
        if face_box:
            info["FaceBox"] = face_box
        if self.last_emotion_status:
            info["EmotionStatus"] = self.last_emotion_status

        if not self.age_gender.ok:
            info["Age/Gender"] = f"model files not found at {self.model_dir}"
        elif self.last_age_gender:
            info["Gender"] = self.last_age_gender["gender"]
            info["Age"] = self.last_age_gender["age"]
        else:
            info["Age/Gender"] = "estimating..."

        # Draw landmarks only if explicitly enabled (keeps video clean by default).
        if DRAW_LANDMARKS:
            for p in pts[::12]:
                cv2.circle(frame_bgr, (int(p[0]), int(p[1])), 1, (0, 255, 0), -1)

        return frame_bgr, info

    def _analyze_pose_only(self, frame_bgr):
        self.frame_i += 1
        pose_info = self._analyze_pose(frame_bgr)

        info = {"AnalysisMode": "pose"}
        self._merge_pose_into_info(info, pose_info)

        pose_status = str(info.get("PoseStatus", ""))
        if pose_status == "ok":
            info["status"] = "Pose tracking"
        elif pose_status == "No pose":
            info["status"] = "No posture"
        elif pose_status:
            info["status"] = pose_status
        else:
            info["status"] = "Pose unavailable"

        return frame_bgr, info

    def analyze(self, frame_bgr, mode="face"):
        mode_key = self._normalize_mode(mode)
        if mode_key == "pose":
            return self._analyze_pose_only(frame_bgr)
        return self._analyze_face_only(frame_bgr)

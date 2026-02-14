import shutil
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions


NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

ANGLE_KEYS = (
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
    "left_elbow",
    "right_elbow",
    "torso_lean",
)

DEFAULT_MODEL_NAMES = (
    "pose_landmarker_lite.task",
    "pose_landmarker_full.task",
    "pose_landmarker_heavy.task",
)

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


def _clip01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


class PoseAnalyzer:
    """
    CPU-friendly MediaPipe Pose Landmarker wrapper with:
    - single-person pose selection
    - angle extraction + EMA smoothing
    - short temporal history for motion features
    """

    _LANDMARKER_CACHE: Dict[Tuple[str, float, float, float], vision.PoseLandmarker] = {}
    _MODEL_BYTES_CACHE: Dict[str, bytes] = {}

    def __init__(
        self,
        model_dir: str = "assets/models",
        model_name: Optional[str] = None,
        analysis_width: int = 512,
        history_seconds: float = 2.0,
        ema_alpha: float = 0.35,
        auto_download: bool = False,
        min_pose_detection_confidence: float = 0.5,
        min_pose_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        project_root = Path(__file__).resolve().parents[2]
        model_dir_path = Path(model_dir)
        if not model_dir_path.is_absolute():
            model_dir_path = (project_root / model_dir_path).resolve()

        self.model_dir = model_dir_path
        self.model_path = self._resolve_model_path(
            model_dir=self.model_dir,
            model_name=model_name,
            auto_download=auto_download,
        )

        self.analysis_width = max(0, int(analysis_width))
        self.history_seconds = max(0.5, float(history_seconds))
        self.ema_alpha = _clip01(ema_alpha)

        self.ok = False
        self.reason = ""
        self.landmarker: Optional[vision.PoseLandmarker] = None

        self._last_timestamp_ms = 0
        self._angle_ema: Dict[str, float] = {}
        self._history: Deque[Dict[str, object]] = deque()
        self.last_result = self._empty_result("pose not initialized")

        if self.model_path is None:
            expected = ", ".join(DEFAULT_MODEL_NAMES)
            self.reason = f"pose model file missing in {self.model_dir} (expected: {expected})"
            self.last_result = self._empty_result(self.reason)
            return

        try:
            self.landmarker = self._get_or_create_landmarker(
                model_path=self.model_path,
                min_pose_detection_confidence=min_pose_detection_confidence,
                min_pose_presence_confidence=min_pose_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self.ok = True
            self.reason = "ok"
            self.last_result = self._empty_result("No pose")
        except Exception as exc:
            self.reason = f"pose init failed: {exc}"
            self.last_result = self._empty_result(self.reason)

    def _resolve_model_path(
        self,
        model_dir: Path,
        model_name: Optional[str],
        auto_download: bool,
    ) -> Optional[Path]:
        model_dir.mkdir(parents=True, exist_ok=True)

        if model_name:
            p = Path(model_name)
            if not p.is_absolute():
                p = model_dir / p
            return p if p.exists() else None

        for name in DEFAULT_MODEL_NAMES:
            p = model_dir / name
            if p.exists():
                return p

        task_files = sorted(model_dir.glob("*.task"))
        if task_files:
            return task_files[0]

        if auto_download:
            target = model_dir / DEFAULT_MODEL_NAMES[0]
            try:
                with urlopen(DEFAULT_MODEL_URL, timeout=20) as response, open(target, "wb") as out_f:
                    shutil.copyfileobj(response, out_f)
                if target.exists() and target.stat().st_size > 0:
                    return target
            except URLError:
                return None
            except Exception:
                return None

        return None

    @classmethod
    def _get_or_create_landmarker(
        cls,
        model_path: Path,
        min_pose_detection_confidence: float,
        min_pose_presence_confidence: float,
        min_tracking_confidence: float,
    ) -> vision.PoseLandmarker:
        key = (
            str(model_path),
            float(min_pose_detection_confidence),
            float(min_pose_presence_confidence),
            float(min_tracking_confidence),
        )
        cached = cls._LANDMARKER_CACHE.get(key)
        if cached is not None:
            return cached

        common_kwargs = dict(
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=float(min_pose_detection_confidence),
            min_pose_presence_confidence=float(min_pose_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
            output_segmentation_masks=False,
        )

        landmarker = None
        model_path_str = str(model_path)

        # Prefer model bytes to avoid platform-specific absolute-path parsing issues.
        try:
            model_bytes = cls._MODEL_BYTES_CACHE.get(model_path_str)
            if model_bytes is None:
                model_bytes = Path(model_path).read_bytes()
                cls._MODEL_BYTES_CACHE[model_path_str] = model_bytes
            options = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=model_bytes),
                **common_kwargs,
            )
            landmarker = vision.PoseLandmarker.create_from_options(options)
        except Exception:
            # Fallback to path mode.
            options = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path_str),
                **common_kwargs,
            )
            landmarker = vision.PoseLandmarker.create_from_options(options)

        cls._LANDMARKER_CACHE[key] = landmarker
        return landmarker

    @staticmethod
    def _empty_angles() -> Dict[str, Optional[float]]:
        return {k: None for k in ANGLE_KEYS}

    @staticmethod
    def _empty_motion() -> Dict[str, float]:
        return {
            "duration_s": 0.0,
            "ankle_speed": 0.0,
            "ankle_horizontal_speed": 0.0,
            "ankle_vertical_speed": 0.0,
            "hip_vertical_speed": 0.0,
            "hip_vertical_trend": 0.0,
            "hip_vertical_std": 0.0,
            "stride_length": 0.0,
            "stride_variation": 0.0,
            "cadence": 0.0,
            "cadence_xy": 0.0,
            "cadence_y": 0.0,
            "knee_lift_peak": 0.0,
        }

    def _empty_result(self, status: str) -> Dict[str, object]:
        return {
            "PoseStatus": status,
            "PoseConf": 0.0,
            "PoseLandmarks": [],
            "PoseBox": None,
            "PoseAngles": self._empty_angles(),
            "PoseJoints": {},
            "PoseMotion": self._empty_motion(),
        }

    def _next_timestamp_ms(self) -> int:
        ts = int(time.time() * 1000)
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts

    @staticmethod
    def _lm_point(landmarks, idx: int) -> Optional[np.ndarray]:
        if landmarks is None or idx >= len(landmarks):
            return None
        lm = landmarks[idx]
        if lm.x is None or lm.y is None:
            return None
        return np.array([float(lm.x), float(lm.y)], dtype=np.float32)

    @staticmethod
    def _angle(a: Optional[np.ndarray], b: Optional[np.ndarray], c: Optional[np.ndarray]) -> Optional[float]:
        if a is None or b is None or c is None:
            return None
        ba = a - b
        bc = c - b
        nba = float(np.linalg.norm(ba))
        nbc = float(np.linalg.norm(bc))
        if nba < 1e-6 or nbc < 1e-6:
            return None
        cosv = float(np.dot(ba, bc) / (nba * nbc))
        cosv = max(-1.0, min(1.0, cosv))
        return float(np.degrees(np.arccos(cosv)))

    @staticmethod
    def _midpoint(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if a is None and b is None:
            return None
        if a is None:
            return b.copy()
        if b is None:
            return a.copy()
        return (a + b) / 2.0

    @staticmethod
    def _to_json_point(p: Optional[np.ndarray]) -> Optional[List[float]]:
        if p is None:
            return None
        return [round(float(p[0]), 4), round(float(p[1]), 4)]

    @staticmethod
    def _avg_visibility(landmarks) -> float:
        vals = []
        for lm in landmarks:
            if lm.visibility is not None:
                vals.append(float(lm.visibility))
            elif lm.presence is not None:
                vals.append(float(lm.presence))
        if not vals:
            return 0.0
        return _clip01(float(np.mean(vals)))

    @staticmethod
    def _select_prominent_pose(poses) -> int:
        best_idx = 0
        best_score = -1.0
        for i, lms in enumerate(poses):
            vis = []
            xs = []
            ys = []
            for lm in lms:
                xs.append(float(lm.x if lm.x is not None else 0.5))
                ys.append(float(lm.y if lm.y is not None else 0.5))
                if lm.visibility is not None:
                    vis.append(float(lm.visibility))
                elif lm.presence is not None:
                    vis.append(float(lm.presence))
            if not xs or not ys:
                continue
            area = max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
            mean_vis = float(np.mean(vis)) if vis else 0.0
            score = mean_vis + 0.25 * area
            if score > best_score:
                best_score = score
                best_idx = i
        return best_idx

    @staticmethod
    def _compute_bbox(landmarks, frame_shape, min_vis: float = 0.35) -> Optional[Tuple[int, int, int, int]]:
        h, w = frame_shape[:2]
        xs = []
        ys = []
        for lm in landmarks:
            vis = float(lm.visibility) if lm.visibility is not None else 0.0
            if vis < min_vis:
                continue
            if lm.x is None or lm.y is None:
                continue
            xs.append(_clip01(lm.x))
            ys.append(_clip01(lm.y))

        if len(xs) < 4:
            xs = []
            ys = []
            for lm in landmarks:
                if lm.x is None or lm.y is None:
                    continue
                xs.append(_clip01(lm.x))
                ys.append(_clip01(lm.y))

        if not xs or not ys:
            return None

        x1 = int(min(xs) * w)
        y1 = int(min(ys) * h)
        x2 = int(max(xs) * w)
        y2 = int(max(ys) * h)
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    @staticmethod
    def _serialize_landmarks(landmarks, world_landmarks) -> List[Dict[str, object]]:
        out: List[Dict[str, object]] = []
        for i, lm in enumerate(landmarks):
            conf = lm.visibility if lm.visibility is not None else lm.presence
            item = {
                "id": i,
                "x": round(float(lm.x or 0.0), 5),
                "y": round(float(lm.y or 0.0), 5),
                "z": round(float(lm.z or 0.0), 5),
                "visibility": round(float(conf or 0.0), 5),
            }
            if world_landmarks is not None and i < len(world_landmarks):
                wlm = world_landmarks[i]
                item["world"] = [
                    round(float(wlm.x or 0.0), 5),
                    round(float(wlm.y or 0.0), 5),
                    round(float(wlm.z or 0.0), 5),
                ]
            out.append(item)
        return out

    def _compute_angles(self, landmarks) -> Dict[str, Optional[float]]:
        l_sh = self._lm_point(landmarks, LEFT_SHOULDER)
        r_sh = self._lm_point(landmarks, RIGHT_SHOULDER)
        l_el = self._lm_point(landmarks, LEFT_ELBOW)
        r_el = self._lm_point(landmarks, RIGHT_ELBOW)
        l_wr = self._lm_point(landmarks, LEFT_WRIST)
        r_wr = self._lm_point(landmarks, RIGHT_WRIST)
        l_hp = self._lm_point(landmarks, LEFT_HIP)
        r_hp = self._lm_point(landmarks, RIGHT_HIP)
        l_kn = self._lm_point(landmarks, LEFT_KNEE)
        r_kn = self._lm_point(landmarks, RIGHT_KNEE)
        l_ak = self._lm_point(landmarks, LEFT_ANKLE)
        r_ak = self._lm_point(landmarks, RIGHT_ANKLE)

        sh_mid = self._midpoint(l_sh, r_sh)
        hp_mid = self._midpoint(l_hp, r_hp)

        torso_lean = None
        if sh_mid is not None and hp_mid is not None:
            torso_v = sh_mid - hp_mid
            n = float(np.linalg.norm(torso_v))
            if n >= 1e-6:
                torso_v /= n
                vertical = np.array([0.0, -1.0], dtype=np.float32)
                cosv = float(np.dot(torso_v, vertical))
                cosv = max(-1.0, min(1.0, cosv))
                torso_lean = float(np.degrees(np.arccos(cosv)))

        return {
            "left_knee": self._angle(l_hp, l_kn, l_ak),
            "right_knee": self._angle(r_hp, r_kn, r_ak),
            "left_hip": self._angle(l_sh, l_hp, l_kn),
            "right_hip": self._angle(r_sh, r_hp, r_kn),
            "left_elbow": self._angle(l_sh, l_el, l_wr),
            "right_elbow": self._angle(r_sh, r_el, r_wr),
            "torso_lean": torso_lean,
        }

    def _smooth_angles(self, angles: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
        smoothed: Dict[str, Optional[float]] = {}
        for k in ANGLE_KEYS:
            v = angles.get(k)
            if v is None:
                smoothed[k] = round(self._angle_ema[k], 2) if k in self._angle_ema else None
                continue
            prev = self._angle_ema.get(k)
            if prev is None:
                ema = float(v)
            else:
                ema = (1.0 - self.ema_alpha) * float(prev) + self.ema_alpha * float(v)
            self._angle_ema[k] = ema
            smoothed[k] = round(ema, 2)
        return smoothed

    def _append_history(self, ts_s: float, joints: Dict[str, Optional[np.ndarray]]) -> None:
        sample = {
            "ts": float(ts_s),
            "hip": self._midpoint(joints.get("left_hip"), joints.get("right_hip")),
            "left_ankle": joints.get("left_ankle"),
            "right_ankle": joints.get("right_ankle"),
            "left_knee": joints.get("left_knee"),
            "right_knee": joints.get("right_knee"),
        }
        self._history.append(sample)

        cutoff = float(ts_s) - self.history_seconds
        while self._history and float(self._history[0]["ts"]) < cutoff:
            self._history.popleft()

    @staticmethod
    def _mean_abs_velocity(samples: List[Dict[str, object]], key: str, axis: Optional[int]) -> float:
        values = []
        for s0, s1 in zip(samples[:-1], samples[1:]):
            p0 = s0.get(key)
            p1 = s1.get(key)
            if p0 is None or p1 is None:
                continue
            dt = float(s1["ts"]) - float(s0["ts"])
            if dt <= 1e-6:
                continue
            p0 = np.asarray(p0, dtype=np.float32)
            p1 = np.asarray(p1, dtype=np.float32)
            d = p1 - p0
            if axis is None:
                v = float(np.linalg.norm(d)) / dt
            else:
                v = abs(float(d[axis])) / dt
            values.append(v)
        if not values:
            return 0.0
        return float(np.mean(values))

    @staticmethod
    def _signed_velocity(samples: List[Dict[str, object]], key: str, axis: int) -> float:
        s_first = None
        s_last = None
        for s in samples:
            p = s.get(key)
            if p is None:
                continue
            if s_first is None:
                s_first = s
            s_last = s
        if s_first is None or s_last is None or s_first is s_last:
            return 0.0
        p0 = np.asarray(s_first.get(key), dtype=np.float32)
        p1 = np.asarray(s_last.get(key), dtype=np.float32)
        dt = float(s_last["ts"]) - float(s_first["ts"])
        if dt <= 1e-6:
            return 0.0
        return float((p1[axis] - p0[axis]) / dt)

    @staticmethod
    def _crossing_rate(signal: List[float], ts: List[float], deadband: float) -> float:
        if len(signal) < 3 or len(ts) < 3:
            return 0.0
        duration = ts[-1] - ts[0]
        if duration <= 1e-6:
            return 0.0

        centered = np.asarray(signal, dtype=np.float32) - float(np.mean(signal))
        crossings = 0
        prev = float(centered[0])
        for cur_v in centered[1:]:
            cur = float(cur_v)
            if abs(prev) < deadband and abs(cur) < deadband:
                prev = cur
                continue
            if (prev <= 0.0 < cur) or (prev >= 0.0 > cur):
                crossings += 1
            prev = cur

        return float(crossings) / duration

    @classmethod
    def _cadence_xy(cls, samples: List[Dict[str, object]]) -> float:
        signal = []
        ts = []
        for s in samples:
            la = s.get("left_ankle")
            ra = s.get("right_ankle")
            if la is None or ra is None:
                continue
            la = np.asarray(la, dtype=np.float32)
            ra = np.asarray(ra, dtype=np.float32)
            signal.append(float(la[0] - ra[0]))
            ts.append(float(s["ts"]))
        return cls._crossing_rate(signal, ts, deadband=0.012)

    @classmethod
    def _cadence_y(cls, samples: List[Dict[str, object]]) -> float:
        left_y = []
        right_y = []
        ts_l = []
        ts_r = []
        for s in samples:
            la = s.get("left_ankle")
            ra = s.get("right_ankle")
            if la is not None:
                la = np.asarray(la, dtype=np.float32)
                left_y.append(float(la[1]))
                ts_l.append(float(s["ts"]))
            if ra is not None:
                ra = np.asarray(ra, dtype=np.float32)
                right_y.append(float(ra[1]))
                ts_r.append(float(s["ts"]))

        # Crossing rate is ~2x oscillation cycles/sec; divide by 2 for cycle cadence.
        left_rate = 0.5 * cls._crossing_rate(left_y, ts_l, deadband=0.008)
        right_rate = 0.5 * cls._crossing_rate(right_y, ts_r, deadband=0.008)
        vals = [v for v in (left_rate, right_rate) if v > 0.0]
        if not vals:
            return 0.0
        return float(np.mean(vals))

    def _motion_features(self) -> Dict[str, float]:
        samples = list(self._history)
        if len(samples) < 2:
            return self._empty_motion()

        duration = float(samples[-1]["ts"]) - float(samples[0]["ts"])
        if duration <= 1e-6:
            return self._empty_motion()

        ankle_speed = np.mean(
            [
                self._mean_abs_velocity(samples, "left_ankle", axis=None),
                self._mean_abs_velocity(samples, "right_ankle", axis=None),
            ]
        )
        ankle_h_speed = np.mean(
            [
                self._mean_abs_velocity(samples, "left_ankle", axis=0),
                self._mean_abs_velocity(samples, "right_ankle", axis=0),
            ]
        )
        ankle_v_speed = np.mean(
            [
                self._mean_abs_velocity(samples, "left_ankle", axis=1),
                self._mean_abs_velocity(samples, "right_ankle", axis=1),
            ]
        )
        hip_v_speed = self._mean_abs_velocity(samples, "hip", axis=1)
        hip_v_trend = self._signed_velocity(samples, "hip", axis=1)

        hip_y = []
        stride_vals = []
        knee_lifts = []
        for s in samples:
            hip = s.get("hip")
            la = s.get("left_ankle")
            ra = s.get("right_ankle")
            lk = s.get("left_knee")
            rk = s.get("right_knee")

            if hip is not None:
                hip = np.asarray(hip, dtype=np.float32)
                hip_y.append(float(hip[1]))
                if lk is not None:
                    lk = np.asarray(lk, dtype=np.float32)
                    knee_lifts.append(max(0.0, float(hip[1] - lk[1])))
                if rk is not None:
                    rk = np.asarray(rk, dtype=np.float32)
                    knee_lifts.append(max(0.0, float(hip[1] - rk[1])))

            if la is not None and ra is not None:
                la = np.asarray(la, dtype=np.float32)
                ra = np.asarray(ra, dtype=np.float32)
                stride_vals.append(abs(float(la[0] - ra[0])))

        hip_v_std = float(np.std(hip_y)) if hip_y else 0.0
        stride_length = float(max(stride_vals)) if stride_vals else 0.0
        stride_var = float(np.std(stride_vals)) if len(stride_vals) > 1 else 0.0
        knee_lift_peak = float(max(knee_lifts)) if knee_lifts else 0.0

        cadence_xy = float(self._cadence_xy(samples))
        cadence_y = float(self._cadence_y(samples))
        cadence = max(cadence_xy, cadence_y)

        return {
            "duration_s": round(duration, 4),
            "ankle_speed": round(float(ankle_speed), 4),
            "ankle_horizontal_speed": round(float(ankle_h_speed), 4),
            "ankle_vertical_speed": round(float(ankle_v_speed), 4),
            "hip_vertical_speed": round(float(hip_v_speed), 4),
            "hip_vertical_trend": round(float(hip_v_trend), 4),
            "hip_vertical_std": round(float(hip_v_std), 4),
            "stride_length": round(float(stride_length), 4),
            "stride_variation": round(float(stride_var), 4),
            "cadence": round(cadence, 4),
            "cadence_xy": round(cadence_xy, 4),
            "cadence_y": round(cadence_y, 4),
            "knee_lift_peak": round(float(knee_lift_peak), 4),
        }

    def analyze(self, frame_bgr) -> Dict[str, object]:
        if not self.ok or self.landmarker is None:
            result = self._empty_result(self.reason or "pose unavailable")
            self.last_result = result
            return result

        src = frame_bgr
        h0, w0 = frame_bgr.shape[:2]
        if self.analysis_width > 0 and w0 > self.analysis_width:
            scale = self.analysis_width / float(w0)
            new_h = max(1, int(h0 * scale))
            src = cv2.resize(frame_bgr, (self.analysis_width, new_h))

        try:
            rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = self._next_timestamp_ms()
            result = self.landmarker.detect_for_video(mp_image, ts_ms)
        except Exception as exc:
            pose_result = self._empty_result(f"pose inference failed: {exc}")
            self.last_result = pose_result
            return pose_result

        if not result.pose_landmarks:
            pose_result = self._empty_result("No pose")
            self.last_result = pose_result
            return pose_result

        idx = self._select_prominent_pose(result.pose_landmarks)
        landmarks = result.pose_landmarks[idx]
        world = None
        if result.pose_world_landmarks and idx < len(result.pose_world_landmarks):
            world = result.pose_world_landmarks[idx]

        pose_conf = self._avg_visibility(landmarks)
        raw_angles = self._compute_angles(landmarks)
        smooth_angles = self._smooth_angles(raw_angles)

        joints = {
            "left_hip": self._lm_point(landmarks, LEFT_HIP),
            "right_hip": self._lm_point(landmarks, RIGHT_HIP),
            "left_knee": self._lm_point(landmarks, LEFT_KNEE),
            "right_knee": self._lm_point(landmarks, RIGHT_KNEE),
            "left_ankle": self._lm_point(landmarks, LEFT_ANKLE),
            "right_ankle": self._lm_point(landmarks, RIGHT_ANKLE),
            "left_shoulder": self._lm_point(landmarks, LEFT_SHOULDER),
            "right_shoulder": self._lm_point(landmarks, RIGHT_SHOULDER),
            "nose": self._lm_point(landmarks, NOSE),
        }

        ts_s = time.time()
        self._append_history(ts_s, joints)
        motion = self._motion_features()

        pose_result = {
            "PoseStatus": "ok",
            "PoseConf": round(pose_conf, 4),
            "PoseLandmarks": self._serialize_landmarks(landmarks, world),
            "PoseBox": self._compute_bbox(landmarks, frame_bgr.shape),
            "PoseAngles": smooth_angles,
            "PoseJoints": {k: self._to_json_point(v) for k, v in joints.items()},
            "PoseMotion": motion,
        }
        self.last_result = pose_result
        return pose_result

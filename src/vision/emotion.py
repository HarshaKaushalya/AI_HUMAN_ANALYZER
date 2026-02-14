from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np


FERPLUS_LABELS = [
    "Neutral",
    "Happy",
    "Surprise",
    "Sad",
    "Anger",
    "Disgust",
    "Fear",
    "Contempt",
]

AFFECTNET7_LABELS = [
    "Anger",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]

DEFAULT_MODEL_CANDIDATES = (
    "emotion-ferplus-8.onnx",
    "emotion_ferplus.onnx",
    "ferplus.onnx",
    "emotion.onnx",
)

# Landmark indices for heuristic fallback
MOUTH_LEFT = 61
MOUTH_RIGHT = 291
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
FACE_LEFT = 234
FACE_RIGHT = 454
BROW_LEFT = 70
BROW_RIGHT = 300
EYE_TOP_LEFT = 159
EYE_TOP_RIGHT = 386


def _softmax(logits):
    x = logits.astype(np.float32)
    x = x - float(np.max(x))
    e = np.exp(x)
    s = float(np.sum(e)) + 1e-6
    return e / s


def _dist(a, b):
    return float(np.linalg.norm(a - b))


def _clamp01(x):
    return max(0.0, min(1.0, float(x)))


class EmotionRecognizer:
    """
    Emotion recognizer with two modes:
    - ONNX model inference (preferred)
    - Landmark heuristic fallback when model is unavailable
    """

    def __init__(self, model_dir, model_name=None, smooth_window=7, enable_fallback=True):
        self.history = deque(maxlen=max(1, int(smooth_window)))
        self.enable_fallback = bool(enable_fallback)
        self.net = None
        self.ok = False
        self.reason = ""
        self.model_path = None

        model_path = self._resolve_model_path(model_dir, model_name)
        if model_path is None:
            self.reason = "heuristic"
            return

        self.model_path = str(model_path)
        try:
            self.net = cv2.dnn.readNetFromONNX(self.model_path)
        except Exception:
            self.reason = "heuristic"
            return

        self.ok = True
        self.reason = "onnx"

    @staticmethod
    def _resolve_model_path(model_dir, model_name):
        base = Path(model_dir)

        if model_name:
            p = Path(model_name)
            if not p.is_absolute():
                p = base / p
            return p if p.exists() else None

        for name in DEFAULT_MODEL_CANDIDATES:
            p = base / name
            if p.exists():
                return p

        onnx_files = sorted(base.glob("*.onnx"))
        if onnx_files:
            return onnx_files[0]
        return None

    @staticmethod
    def _candidate_blobs(face_bgr):
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)

        # FERPlus-style grayscale input
        yield cv2.dnn.blobFromImage(
            gray,
            scalefactor=1.0 / 255.0,
            size=(64, 64),
            mean=(0.0,),
            swapRB=False,
            crop=False,
        )

        # 3-channel 64x64 fallback
        yield cv2.dnn.blobFromImage(
            face_bgr,
            scalefactor=1.0 / 255.0,
            size=(64, 64),
            mean=(0.0, 0.0, 0.0),
            swapRB=True,
            crop=False,
        )

        # 224x224 fallback
        yield cv2.dnn.blobFromImage(
            face_bgr,
            scalefactor=1.0 / 255.0,
            size=(224, 224),
            mean=(0.0, 0.0, 0.0),
            swapRB=True,
            crop=False,
        )

    @staticmethod
    def _labels_for_size(n_classes):
        if n_classes == 8:
            return FERPLUS_LABELS
        if n_classes == 7:
            return AFFECTNET7_LABELS
        return [f"Class_{i}" for i in range(n_classes)]

    def _smooth(self, label, conf):
        self.history.append((label, conf))
        label_counts = Counter(lbl for lbl, _ in self.history)
        smooth_label = label_counts.most_common(1)[0][0]
        smooth_conf_vals = [c for lbl, c in self.history if lbl == smooth_label]
        smooth_conf = float(np.mean(smooth_conf_vals)) if smooth_conf_vals else float(conf)
        return smooth_label, smooth_conf

    def _predict_model(self, face_bgr):
        if not self.ok:
            return None
        if face_bgr is None or face_bgr.size == 0:
            return None

        logits = None
        for blob in self._candidate_blobs(face_bgr):
            try:
                self.net.setInput(blob)
                out = self.net.forward()
            except cv2.error:
                continue

            if out is None:
                continue

            vec = np.array(out).reshape(-1).astype(np.float32)
            if vec.size < 2:
                continue
            logits = vec
            break

        if logits is None:
            return None

        probs = _softmax(logits)
        labels = self._labels_for_size(int(probs.size))
        idx = int(np.argmax(probs))
        return labels[idx], float(probs[idx])

    @staticmethod
    def _predict_heuristic(pts, ear):
        if pts is None or ear is None or len(pts) <= FACE_RIGHT:
            return None

        face_w = _dist(pts[FACE_LEFT], pts[FACE_RIGHT]) + 1e-6
        mouth_w = _dist(pts[MOUTH_LEFT], pts[MOUTH_RIGHT])
        mouth_h = _dist(pts[MOUTH_TOP], pts[MOUTH_BOTTOM])
        smile_ratio = mouth_w / face_w
        mouth_open_ratio = mouth_h / face_w

        brow_to_eye = (
            abs(float(pts[BROW_LEFT][1] - pts[EYE_TOP_LEFT][1]))
            + abs(float(pts[BROW_RIGHT][1] - pts[EYE_TOP_RIGHT][1]))
        ) / 2.0
        brow_lift_ratio = brow_to_eye / face_w

        label = "Neutral"
        conf = 0.5

        if ear < 0.16:
            label = "Eyes Closed"
            conf = _clamp01((0.18 - ear) / 0.08)
        elif smile_ratio > 0.40 and mouth_open_ratio < 0.060:
            label = "Smiling"
            conf = _clamp01((smile_ratio - 0.38) / 0.12)
        elif smile_ratio > 0.42 and mouth_open_ratio >= 0.060:
            label = "Happy"
            conf = _clamp01(
                0.55 * ((smile_ratio - 0.40) / 0.12)
                + 0.45 * ((mouth_open_ratio - 0.055) / 0.08)
            )
        elif mouth_open_ratio > 0.095 and brow_lift_ratio > 0.048:
            label = "Surprised"
            conf = _clamp01(
                0.6 * ((mouth_open_ratio - 0.085) / 0.08)
                + 0.4 * ((brow_lift_ratio - 0.040) / 0.03)
            )
        elif mouth_open_ratio > 0.075:
            label = "Talking / Open Mouth"
            conf = _clamp01((mouth_open_ratio - 0.070) / 0.08)
        else:
            conf = _clamp01(0.4 + 0.8 * (smile_ratio - 0.32))

        return label, conf

    def predict(self, face_bgr=None, pts=None, ear=None):
        # Preferred: real ONNX model
        model_pred = self._predict_model(face_bgr)
        if model_pred is not None:
            label, conf = self._smooth(*model_pred)
            return {"emotion": label, "confidence": conf, "status": "onnx"}

        # Fallback: heuristic from landmarks
        if self.enable_fallback:
            heuristic_pred = self._predict_heuristic(pts, ear)
            if heuristic_pred is not None:
                label, conf = self._smooth(*heuristic_pred)
                status = "heuristic" if not self.ok else "heuristic (onnx mismatch)"
                return {"emotion": label, "confidence": conf, "status": status}

        if self.ok:
            status = "onnx input mismatch"
        else:
            status = self.reason or "emotion unavailable"
        return {"emotion": "Unknown", "confidence": 0.0, "status": status}

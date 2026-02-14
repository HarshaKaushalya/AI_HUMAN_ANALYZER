from typing import Dict, Optional


ACTIVITY_LABELS = ("standing", "sitting", "walking", "running", "climbing", "unknown")


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _safe_float(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _mean(a: Optional[float], b: Optional[float]) -> Optional[float]:
    vals = [v for v in (a, b) if v is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _triangle_score(value: float, low: float, center: float, high: float) -> float:
    if value <= low or value >= high:
        return 0.0
    if value <= center:
        return _clamp01((value - low) / max(1e-6, center - low))
    return _clamp01((high - value) / max(1e-6, high - center))


def _ramp_score(value: float, low: float, high: float) -> float:
    if value <= low:
        return 0.0
    if value >= high:
        return 1.0
    return _clamp01((value - low) / max(1e-6, high - low))


class ActivityRecognizer:
    """
    Hybrid activity recognition from pose landmarks:
    - rule scores from angles/joints
    - temporal features from short motion history
    - hysteresis to prevent rapid label flips
    """

    def __init__(
        self,
        min_pose_conf: float = 0.35,
        min_activity_score: float = 0.40,
        switch_margin: float = 0.05,
        hold_frames: int = 2,
    ) -> None:
        self.min_pose_conf = float(min_pose_conf)
        self.min_activity_score = float(min_activity_score)
        self.switch_margin = float(switch_margin)
        self.hold_frames = max(1, int(hold_frames))

        self.current_label = "unknown"
        self.current_score = 0.0
        self._candidate_label: Optional[str] = None
        self._candidate_count = 0

    @staticmethod
    def _posture(angles: Dict[str, Optional[float]]) -> str:
        lean = angles.get("torso_lean")
        if lean is None:
            return "unknown"
        lean = abs(float(lean))
        if lean < 12.0:
            return "upright"
        if lean < 24.0:
            return "leaning"
        return "slouching"

    def _score_activities(self, pose_info: Dict[str, object]) -> Dict[str, float]:
        angles = pose_info.get("PoseAngles", {}) or {}
        motion = pose_info.get("PoseMotion", {}) or {}
        joints = pose_info.get("PoseJoints", {}) or {}

        l_knee = angles.get("left_knee")
        r_knee = angles.get("right_knee")
        torso_lean = _safe_float(angles.get("torso_lean"), default=25.0)
        knee_avg = _mean(l_knee, r_knee)

        lh = joints.get("left_hip")
        rh = joints.get("right_hip")
        lk = joints.get("left_knee")
        rk = joints.get("right_knee")

        hip_y = None
        knee_y = None
        if lh and rh:
            hip_y = (float(lh[1]) + float(rh[1])) / 2.0
        elif lh:
            hip_y = float(lh[1])
        elif rh:
            hip_y = float(rh[1])
        if lk and rk:
            knee_y = (float(lk[1]) + float(rk[1])) / 2.0
        elif lk:
            knee_y = float(lk[1])
        elif rk:
            knee_y = float(rk[1])

        hip_above_knee = 0.0
        hip_knee_close = 0.0
        if hip_y is not None and knee_y is not None:
            gap = float(knee_y - hip_y)
            hip_above_knee = _clamp01((gap - 0.08) / 0.18)
            hip_knee_close = _clamp01(1.0 - abs(gap - 0.03) / 0.12)

        knee_bent = 0.0
        knee_extended = 0.0
        if knee_avg is not None:
            knee_bent = _triangle_score(float(knee_avg), 65.0, 100.0, 130.0)
            knee_extended = _triangle_score(float(knee_avg), 140.0, 172.0, 185.0)

        upright = _clamp01(1.0 - torso_lean / 30.0)

        cadence = _safe_float(motion.get("cadence"))
        cadence_xy = _safe_float(motion.get("cadence_xy"), cadence)
        cadence_y = _safe_float(motion.get("cadence_y"), cadence)
        cadence = max(cadence, cadence_xy, cadence_y)
        ankle_speed = _safe_float(motion.get("ankle_speed"))
        ankle_h_speed = _safe_float(motion.get("ankle_horizontal_speed"))
        ankle_v_speed = _safe_float(motion.get("ankle_vertical_speed"))
        hip_v_std = _safe_float(motion.get("hip_vertical_std"))
        hip_v_trend = _safe_float(motion.get("hip_vertical_trend"))
        stride_length = _safe_float(motion.get("stride_length"))
        stride_var = _safe_float(motion.get("stride_variation"))
        knee_lift_peak = _safe_float(motion.get("knee_lift_peak"))
        duration = _safe_float(motion.get("duration_s"))

        temporal_ready = 1.0 if duration >= 0.6 else _clamp01(duration / 0.6)
        motion_energy = _clamp01(
            0.55 * ((ankle_speed - 0.06) / 0.34)
            + 0.45 * ((cadence - 0.8) / 2.2)
        )

        standing = (
            0.40 * knee_extended
            + 0.40 * hip_above_knee
            + 0.20 * upright
        )
        # Prevent static labels from dominating during clear locomotion.
        standing *= (1.0 - 0.78 * motion_energy)

        sitting = (
            0.45 * knee_bent
            + 0.35 * hip_knee_close
            + 0.20 * upright
        )
        sitting *= (1.0 - 0.58 * motion_energy)

        walk_cad = _triangle_score(cadence, 0.6, 1.8, 3.2)
        walk_speed = _triangle_score(ankle_speed, 0.08, 0.28, 0.65)
        walk_stride = _triangle_score(stride_length, 0.06, 0.18, 0.35)
        walk_stable = _clamp01(1.0 - hip_v_std / 0.08)
        walking = temporal_ready * (
            0.30 * walk_cad
            + 0.30 * walk_speed
            + 0.25 * walk_stride
            + 0.15 * walk_stable
        )

        run_cad = _triangle_score(cadence, 1.3, 2.4, 4.4)
        # Normalized-coordinate ankle speed rarely reaches near 1.0 in common webcam videos.
        run_speed = _triangle_score(ankle_speed, 0.12, 0.34, 0.95)
        run_stride = _triangle_score(stride_length, 0.08, 0.22, 0.52)
        run_bounce = _triangle_score(ankle_v_speed, 0.06, 0.24, 0.95)
        run_knee = _triangle_score(knee_lift_peak, 0.015, 0.085, 0.26)
        running = temporal_ready * (
            0.25 * run_cad
            + 0.30 * run_speed
            + 0.20 * run_stride
            + 0.15 * run_bounce
            + 0.10 * run_knee
        )

        # Running signature is monotonic with speed/cadence and catches frontal-camera running.
        run_signature = temporal_ready * (
            0.30 * _ramp_score(cadence, 1.1, 2.3)
            + 0.28 * _ramp_score(ankle_speed, 0.10, 0.30)
            + 0.18 * _ramp_score(ankle_v_speed, 0.07, 0.20)
            + 0.12 * _ramp_score(knee_lift_peak, 0.02, 0.08)
            + 0.12 * _ramp_score(stride_var, 0.008, 0.028)
        )
        running = max(running, run_signature)

        upward = _clamp01((-hip_v_trend - 0.015) / 0.18)
        vertical_bias = _clamp01((ankle_v_speed - ankle_h_speed + 0.03) / 0.22)
        climb_knee = _triangle_score(knee_lift_peak, 0.02, 0.12, 0.28)
        climb_cad = _triangle_score(cadence, 0.4, 1.4, 3.0)
        climbing = temporal_ready * (
            0.35 * upward
            + 0.25 * climb_knee
            + 0.25 * vertical_bias
            + 0.15 * climb_cad
        )

        # Slight suppression to avoid classifying static poses as motion classes.
        if ankle_speed < 0.05 and stride_var < 0.01:
            walking *= 0.35
            running *= 0.20
            climbing *= 0.30

        # Motion-first bias helps avoid "standing" lock when subject is clearly moving.
        if motion_energy > 0.42:
            walking = min(1.0, walking + 0.12 * motion_energy)
            running = min(1.0, running + 0.15 * motion_energy)

        # If running signature is clear, strongly downweight standing/walking.
        if run_signature > 0.52:
            standing *= 0.20
            walking *= 0.62
            running = min(1.0, max(running, 0.70 * run_signature + 0.22))
        elif run_signature > 0.40:
            standing *= 0.38
            walking *= 0.78

        return {
            "standing": _clamp01(standing),
            "sitting": _clamp01(sitting),
            "walking": _clamp01(walking),
            "running": _clamp01(running),
            "climbing": _clamp01(climbing),
        }

    def _apply_hysteresis(self, candidate_label: str, candidate_score: float) -> None:
        if candidate_label == self.current_label:
            self.current_score = 0.7 * self.current_score + 0.3 * candidate_score
            self._candidate_label = None
            self._candidate_count = 0
            return

        force_switch = candidate_score >= 0.82
        stronger = candidate_score >= (self.current_score + self.switch_margin)
        persistent_confident = candidate_score >= max(self.min_activity_score + 0.05, 0.5)

        if force_switch or stronger or self.current_label == "unknown":
            if self._candidate_label != candidate_label:
                self._candidate_label = candidate_label
                self._candidate_count = 1
            else:
                self._candidate_count += 1

            required = 1 if force_switch or self.current_label == "unknown" else self.hold_frames
            if self._candidate_count >= required:
                self.current_label = candidate_label
                self.current_score = candidate_score
                self._candidate_label = None
                self._candidate_count = 0
            return

        # Allow switching after sustained confident disagreement, even if slightly weaker.
        if persistent_confident:
            if self._candidate_label != candidate_label:
                self._candidate_label = candidate_label
                self._candidate_count = 1
            else:
                self._candidate_count += 1
            if self._candidate_count >= (self.hold_frames + 2):
                self.current_label = candidate_label
                self.current_score = candidate_score
                self._candidate_label = None
                self._candidate_count = 0
            else:
                self.current_score = 0.98 * self.current_score
            return

        self._candidate_label = None
        self._candidate_count = 0
        self.current_score = 0.96 * self.current_score

    def classify(self, pose_info: Dict[str, object]) -> Dict[str, object]:
        pose_conf = _safe_float(pose_info.get("PoseConf"))
        pose_status = str(pose_info.get("PoseStatus", ""))
        angles = pose_info.get("PoseAngles", {}) or {}
        posture = self._posture(angles)

        if pose_status != "ok" or pose_conf < self.min_pose_conf:
            self._apply_hysteresis("unknown", _clamp01(pose_conf * 0.6))
            return {
                "Activity": self.current_label,
                "ActivityConf": round(_clamp01(self.current_score * max(pose_conf, 0.25)), 4),
                "Posture": posture,
            }

        scores = self._score_activities(pose_info)
        motion = pose_info.get("PoseMotion", {}) or {}
        ankle_speed = _safe_float(motion.get("ankle_speed"))
        ankle_v_speed = _safe_float(motion.get("ankle_vertical_speed"))
        stride_var = _safe_float(motion.get("stride_variation"))
        knee_lift_peak = _safe_float(motion.get("knee_lift_peak"))
        cadence = max(
            _safe_float(motion.get("cadence")),
            _safe_float(motion.get("cadence_xy")),
            _safe_float(motion.get("cadence_y")),
        )

        # Avoid static-class lock when motion indicates locomotion.
        locomotion_gate = (ankle_speed > 0.075 and cadence > 0.9) or (ankle_v_speed > 0.085 and cadence > 0.8)
        if locomotion_gate:
            scores["standing"] *= 0.40
            scores["sitting"] *= 0.35
            scores["walking"] = max(scores["walking"], 0.50)

        # Running override for fast locomotion videos (especially frontal camera).
        running_gate = (
            ankle_speed > 0.145
            and cadence > 1.3
            and (ankle_v_speed > 0.11 or knee_lift_peak > 0.032 or stride_var > 0.011)
        )
        if running_gate:
            run_boost = _clamp01(
                0.55
                + 0.25 * _ramp_score(ankle_speed, 0.145, 0.30)
                + 0.20 * _ramp_score(cadence, 1.3, 2.4)
            )
            scores["running"] = max(scores["running"], run_boost)
            scores["walking"] *= 0.75
            scores["standing"] *= 0.20

        candidate_label = max(scores, key=scores.get)
        candidate_score = float(scores[candidate_label])

        if candidate_score < self.min_activity_score:
            candidate_label = "unknown"
            candidate_score = _clamp01(0.35 + 0.45 * pose_conf)

        self._apply_hysteresis(candidate_label, candidate_score)
        final_conf = _clamp01(self.current_score * pose_conf)

        return {
            "Activity": self.current_label,
            "ActivityConf": round(final_conf, 4),
            "Posture": posture,
        }

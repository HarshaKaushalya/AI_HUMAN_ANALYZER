import cv2

GREEN = (0, 255, 0)
BLACK = (0, 0, 0)
CYAN = (255, 255, 0)
YELLOW = (0, 255, 255)

# MediaPipe Pose (33 landmarks) major body skeleton connections.
POSE_CONNECTIONS = (
    (11, 12),  # shoulders
    (11, 13), (13, 15),  # left arm
    (12, 14), (14, 16),  # right arm
    (11, 23), (12, 24), (23, 24),  # torso
    (23, 25), (25, 27), (27, 29), (29, 31),  # left leg + foot
    (24, 26), (26, 28), (28, 30), (30, 32),  # right leg + foot
    (27, 31), (28, 32),  # heel-to-toe
)


def _put_text(frame, text, org, scale=0.65, color=GREEN, thickness=2):
    thickness = max(2, int(thickness))

    # Outline
    cv2.putText(
        frame,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        BLACK,
        thickness + 2,
        cv2.LINE_AA,
    )

    # Main text
    cv2.putText(
        frame,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_pose_overlay(frame, info):
    pose_status = str(info.get("PoseStatus", ""))
    landmarks = info.get("PoseLandmarks") or []
    if pose_status != "ok" or not landmarks:
        return

    h, w = frame.shape[:2]
    vis_thr = 0.45

    # Convert normalized coords to pixels once.
    pts = {}
    for lm in landmarks:
        try:
            idx = int(lm.get("id", -1))
            x = float(lm.get("x", 0.0))
            y = float(lm.get("y", 0.0))
            vis = float(lm.get("visibility", 0.0))
        except (TypeError, ValueError):
            continue
        if idx < 0:
            continue
        px = int(max(0.0, min(1.0, x)) * w)
        py = int(max(0.0, min(1.0, y)) * h)
        pts[idx] = (px, py, vis)

    # Body box (if available).
    pose_box = info.get("PoseBox")
    if pose_box and len(pose_box) == 4:
        x1, y1, x2, y2 = map(int, pose_box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), CYAN, 1)

    # Draw skeleton links.
    for a, b in POSE_CONNECTIONS:
        pa = pts.get(a)
        pb = pts.get(b)
        if pa is None or pb is None:
            continue
        if pa[2] < vis_thr or pb[2] < vis_thr:
            continue
        cv2.line(frame, (pa[0], pa[1]), (pb[0], pb[1]), CYAN, 2, cv2.LINE_AA)

    # Draw visible keypoints.
    for _, (px, py, vis) in pts.items():
        if vis < vis_thr:
            continue
        cv2.circle(frame, (px, py), 3, GREEN, -1, cv2.LINE_AA)

    # Draw angle labels near joints.
    angles = info.get("PoseAngles", {}) or {}
    angle_labels = (
        ("left_knee", 25, "LK"),
        ("right_knee", 26, "RK"),
        ("left_hip", 23, "LH"),
        ("right_hip", 24, "RH"),
        ("left_elbow", 13, "LE"),
        ("right_elbow", 14, "RE"),
    )
    for key, lm_id, tag in angle_labels:
        p = pts.get(lm_id)
        val = angles.get(key)
        if p is None or val is None or p[2] < vis_thr:
            continue
        try:
            txt = f"{tag}:{float(val):.0f}deg"
        except (TypeError, ValueError):
            continue
        _put_text(frame, txt, (p[0] + 6, p[1] - 6), scale=0.45, color=YELLOW, thickness=1)

    torso_lean = angles.get("torso_lean")
    if torso_lean is not None:
        sh_l = pts.get(11)
        sh_r = pts.get(12)
        hp_l = pts.get(23)
        hp_r = pts.get(24)
        anchor = None
        if sh_l and sh_r and hp_l and hp_r:
            mx = int((sh_l[0] + sh_r[0] + hp_l[0] + hp_r[0]) / 4)
            my = int((sh_l[1] + sh_r[1] + hp_l[1] + hp_r[1]) / 4)
            anchor = (mx, my)
        elif sh_l and sh_r:
            anchor = (int((sh_l[0] + sh_r[0]) / 2), int((sh_l[1] + sh_r[1]) / 2))
        if anchor:
            try:
                txt = f"TL:{float(torso_lean):.0f}deg"
                _put_text(frame, txt, (anchor[0] + 6, anchor[1] - 10), scale=0.45, color=YELLOW, thickness=1)
            except (TypeError, ValueError):
                pass


def draw_info(frame, info, mode="face"):
    mode_key = str(mode or info.get("AnalysisMode", "face")).strip().lower()
    if mode_key in {"posture", "pose"}:
        mode_key = "pose"
    else:
        mode_key = "face"

    emotion = str(info.get("Emotion", "-"))
    conf = str(info.get("EmotionConf", "-"))
    attention = str(info.get("Attention", "-"))
    attention_line = attention if "/100" in attention else f"{attention}/100"
    gender = str(info.get("Gender", "-"))
    age = str(info.get("Age", "-"))
    yaw = str(info.get("Yaw", "-"))
    pitch = str(info.get("Pitch", "-"))
    roll = str(info.get("Roll", "-"))
    blinks = str(info.get("Blinks", "-"))
    status = str(info.get("status", ""))
    pose_status = str(info.get("PoseStatus", ""))
    activity = str(info.get("Activity", "unknown"))
    posture = str(info.get("Posture", "unknown"))

    activity_conf = info.get("ActivityConf", 0.0)
    try:
        activity_conf_txt = f"{float(activity_conf) * 100:.0f}%"
    except (TypeError, ValueError):
        activity_conf_txt = str(activity_conf)

    pose_angles = info.get("PoseAngles", {}) or {}
    lk = pose_angles.get("left_knee")
    rk = pose_angles.get("right_knee")
    try:
        lk_txt = f"{float(lk):.0f}" if lk is not None else "-"
    except (TypeError, ValueError):
        lk_txt = "-"
    try:
        rk_txt = f"{float(rk):.0f}" if rk is not None else "-"
    except (TypeError, ValueError):
        rk_txt = "-"

    head_pose = f"{yaw}/{pitch}/{roll}"

    pose_conf = info.get("PoseConf", 0.0)
    try:
        pose_conf_txt = f"{float(pose_conf) * 100:.0f}%"
    except (TypeError, ValueError):
        pose_conf_txt = "-"

    # Draw requested mode overlay only.
    if mode_key == "pose":
        _draw_pose_overlay(frame, info)

    # Face box only in face mode.
    face_box = info.get("FaceBox")
    if mode_key == "face" and face_box and len(face_box) == 4:
        x1, y1, x2, y2 = map(int, face_box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)

    # ---- BOTTOM-LEFT HUD ----
    h, w = frame.shape[:2]

    px = 12                  # left margin
    line_gap = 26
    bottom_margin = 14

    if mode_key == "pose":
        lh = pose_angles.get("left_hip")
        rh = pose_angles.get("right_hip")
        le = pose_angles.get("left_elbow")
        re = pose_angles.get("right_elbow")
        tl = pose_angles.get("torso_lean")
        try:
            lh_txt = f"{float(lh):.0f}" if lh is not None else "-"
        except (TypeError, ValueError):
            lh_txt = "-"
        try:
            rh_txt = f"{float(rh):.0f}" if rh is not None else "-"
        except (TypeError, ValueError):
            rh_txt = "-"
        try:
            le_txt = f"{float(le):.0f}" if le is not None else "-"
        except (TypeError, ValueError):
            le_txt = "-"
        try:
            re_txt = f"{float(re):.0f}" if re is not None else "-"
        except (TypeError, ValueError):
            re_txt = "-"
        try:
            tl_txt = f"{float(tl):.0f}" if tl is not None else "-"
        except (TypeError, ValueError):
            tl_txt = "-"

        lines = [
            f"Activity: {activity} ({activity_conf_txt})",
            f"Posture: {posture}",
            f"Pose conf: {pose_conf_txt}",
            f"Knee angles L/R: {lk_txt}/{rk_txt}",
            f"Hip angles L/R: {lh_txt}/{rh_txt}",
            f"Elbow angles L/R: {le_txt}/{re_txt}",
            f"Torso lean: {tl_txt}deg",
            f"Pose status: {pose_status}",
        ]
    else:
        lines = [
            f"Emotion: {emotion} ({conf})",
            f"Attention: {attention_line}",
            f"Gender: {gender}",
            f"Age: {age}",
            f"Head pose (Y/P/R): {head_pose}",
            f"Total blinks: {blinks}",
        ]

    # Start from bottom and move upward
    y = h - bottom_margin - (len(lines) - 1) * line_gap

    for i, line in enumerate(lines):
        scale = 0.68 if i == 0 else 0.62
        _put_text(frame, line, (px, y), scale=scale)
        y += line_gap

    # Status message (top-left, small, only if no face)
    if mode_key == "face" and not face_box and status:
        _put_text(frame, f"Status: {status}", (12, 28), scale=0.62)
    elif mode_key == "pose" and status:
        _put_text(frame, f"Status: {status}", (12, 28), scale=0.62)

    # Pose status hint (top-left under status) for quick troubleshooting.
    if mode_key == "pose" and pose_status and pose_status not in ("ok", "No pose"):
        short_pose_status = pose_status
        if len(short_pose_status) > 64:
            short_pose_status = short_pose_status[:61] + "..."
        _put_text(frame, f"Pose: {short_pose_status}", (12, 54), scale=0.52)

    return frame

import streamlit as st
import cv2
import tempfile
import time

from src.pipeline import Analyzer
from src.ui.drawing import draw_info


# ---------------- Page ----------------
st.set_page_config(
    page_title="AI Human Analyzer",
    page_icon="",
    layout="wide",
)

# Professional, minimal styling (no emojis/icons)
st.markdown(
    """
    <style>
    /* Layout */
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* Typography */
    h1, h2, h3 {
        font-weight: 600;
        letter-spacing: 0.2px;
    }

    .subtle {
        color: #6b7280;
        font-size: 0.95rem;
        margin-top: -4px;
        margin-bottom: 0.75rem;
    }

    /* Cards (professional, flat) */
    .card {
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 12px 14px;
        background: #ffffff;
    }

    .card-title {
        font-size: 0.8rem;
        color: #6b7280;
        margin-bottom: 4px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .card-value {
        font-size: 1.25rem;
        font-weight: 600;
        color: #111827;
    }

    /* Frame counter */
    .counter {
        font-size: 0.85rem;
        color: #374151;
        text-align: right;
        padding-top: 6px;
    }

    /* Buttons */
    div.stButton > button {
        width: 100%;
        border-radius: 6px;
        padding: 0.55rem 0.7rem;
        font-weight: 500;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        border-right: 1px solid #e5e7eb;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("AI Human Analyzer")
st.markdown(
    '<div class="subtle">Offline video-based human behavior analysis using computer vision.</div>',
    unsafe_allow_html=True
)

analyzer = Analyzer(
    model_dir="assets/models",
    pose_interval=1,
    pose_analysis_width=512,
    auto_download_pose_model=True,
)


# ---------------- Sidebar Controls ----------------
with st.sidebar:
    st.subheader("Controls")
    uploaded_files = st.file_uploader(
        "Video files (up to 5)",
        type=["mp4", "avi", "mov", "mkv"],
        accept_multiple_files=True,
    )
    if uploaded_files and len(uploaded_files) > 5:
        st.warning("Only the first 5 videos will be used.")
    uploaded_files = (uploaded_files or [])[:5]

    uploaded_names = [v.name for v in uploaded_files]
    if uploaded_names:
        default_name = st.session_state.get("selected_video_name")
        default_idx = uploaded_names.index(default_name) if default_name in uploaded_names else 0
        selected_video_name = st.selectbox(
            "Select video to process",
            uploaded_names,
            index=default_idx,
        )
    else:
        selected_video_name = None
        st.selectbox("Select video to process", ["No videos uploaded"], disabled=True)

    default_mode_idx = 0 if st.session_state.get("analysis_mode", "face") == "face" else 1
    analysis_mode_label = st.radio(
        "Analysis mode",
        ["Face analysis", "Posture analysis"],
        index=default_mode_idx,
    )
    analysis_mode = "face" if analysis_mode_label == "Face analysis" else "pose"

    st.divider()
    fps_limit = st.slider("Display frame rate (FPS)", 1, 30, 12)
    resize_w = st.selectbox("Processing resolution (width)", [480, 640, 800, 960], index=1)

    st.divider()
    c1, c2 = st.columns(2)
    start_btn = c1.button("Start")
    pause_btn = c2.button("Pause")
    reset_btn = st.button("Reset")


# ---------------- Session State ----------------
if "running" not in st.session_state:
    st.session_state.running = False
if "video_path" not in st.session_state:
    st.session_state.video_path = None
if "cap" not in st.session_state:
    st.session_state.cap = None
if "latest_info" not in st.session_state:
    st.session_state.latest_info = {"status": "Waiting..."}
if "total_frames" not in st.session_state:
    st.session_state.total_frames = 0
if "frame_index" not in st.session_state:
    st.session_state.frame_index = 0
if "raw_video_bytes" not in st.session_state:
    st.session_state.raw_video_bytes = None
if "video_library" not in st.session_state:
    st.session_state.video_library = {}
if "selected_video_name" not in st.session_state:
    st.session_state.selected_video_name = None
if "analysis_mode" not in st.session_state:
    st.session_state.analysis_mode = analysis_mode

if st.session_state.analysis_mode != analysis_mode:
    st.session_state.analysis_mode = analysis_mode
    st.session_state.running = False
    st.session_state.latest_info = {
        "status": f"Mode switched to {analysis_mode_label}. Press Start.",
        "AnalysisMode": analysis_mode,
    }


# ---------------- Buttons Logic ----------------
if start_btn:
    st.session_state.running = True

if pause_btn:
    st.session_state.running = False

if reset_btn:
    st.session_state.running = False
    st.session_state.latest_info = {"status": "Waiting...", "AnalysisMode": st.session_state.analysis_mode}
    st.session_state.frame_index = 0

    if st.session_state.cap is not None:
        try:
            st.session_state.cap.release()
        except Exception:
            pass

    st.session_state.cap = None
    st.session_state.video_path = None
    st.session_state.raw_video_bytes = None
    st.rerun()


# ---------------- Load / Switch Selected Video ----------------
current_uploaded_names = []
for up in uploaded_files:
    current_uploaded_names.append(up.name)
    if up.name not in st.session_state.video_library:
        raw_bytes = up.read()
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(raw_bytes)
        st.session_state.video_library[up.name] = {"bytes": raw_bytes, "path": tfile.name}

for name in list(st.session_state.video_library.keys()):
    if name not in current_uploaded_names:
        item = st.session_state.video_library[name]
        if st.session_state.video_path == item["path"]:
            st.session_state.running = False
            if st.session_state.cap is not None:
                try:
                    st.session_state.cap.release()
                except Exception:
                    pass
            st.session_state.cap = None
            st.session_state.video_path = None
            st.session_state.raw_video_bytes = None
            st.session_state.frame_index = 0
            st.session_state.total_frames = 0
            st.session_state.latest_info = {"status": "Waiting...", "AnalysisMode": st.session_state.analysis_mode}
        del st.session_state.video_library[name]

if selected_video_name in st.session_state.video_library:
    st.session_state.selected_video_name = selected_video_name
elif st.session_state.selected_video_name not in st.session_state.video_library:
    st.session_state.selected_video_name = None

active_name = st.session_state.selected_video_name
if active_name:
    item = st.session_state.video_library[active_name]
    if st.session_state.video_path != item["path"] or st.session_state.cap is None:
        st.session_state.running = False
        if st.session_state.cap is not None:
            try:
                st.session_state.cap.release()
            except Exception:
                pass

        cap = cv2.VideoCapture(item["path"])
        if not cap.isOpened():
            st.error(f"Could not open selected video: {active_name}")
            st.stop()

        st.session_state.cap = cap
        st.session_state.video_path = item["path"]
        st.session_state.raw_video_bytes = item["bytes"]
        st.session_state.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        st.session_state.frame_index = 0
        st.session_state.latest_info = {"status": "Waiting...", "AnalysisMode": st.session_state.analysis_mode}
        st.success(f"Video loaded: {active_name}. Press Start in the sidebar.")


# ---------------- Main Layout ----------------
colL, colR = st.columns([2.2, 1], gap="large")

with colL:
    if st.session_state.raw_video_bytes is not None:
        with st.expander("Original Video (Real Playback)", expanded=False):
            st.video(st.session_state.raw_video_bytes)

    st.subheader("Processed Video")
    frame_box = st.empty()

    pcol1, pcol2 = st.columns([3, 1])
    progress = pcol1.progress(0)
    frame_counter = pcol2.empty()

with colR:
    st.subheader("Live Metrics")
    status_box = st.empty()

    c1, c2 = st.columns(2, gap="small")
    c3, c4 = st.columns(2, gap="small")
    c5, c6 = st.columns(2, gap="small")
    c7, c8 = st.columns(2, gap="small")

    m1 = c1.empty()
    m2 = c2.empty()
    m3 = c3.empty()
    m4 = c4.empty()
    m5 = c5.empty()
    m6 = c6.empty()
    m7 = c7.empty()
    m8 = c8.empty()

    age_status_box = st.empty()
    pose_status_box = st.empty()

    raw_expander = st.expander("Raw output", expanded=False)
    with raw_expander:
        raw_box = st.empty()


def card(container, title, value):
    container.markdown(
        f"""
        <div class="card">
            <div class="card-title">{title}</div>
            <div class="card-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_metrics(info, mode):
    mode_key = str(mode or info.get("AnalysisMode", "face")).strip().lower()
    if mode_key in {"posture", "pose"}:
        mode_key = "pose"
    else:
        mode_key = "face"

    def as_pct(v):
        try:
            return f"{float(v) * 100:.0f}%"
        except (TypeError, ValueError):
            return "-"

    def as_float(v, digits=2):
        try:
            return f"{float(v):.{digits}f}"
        except (TypeError, ValueError):
            return "-"

    def as_angle(v):
        try:
            return f"{float(v):.0f}"
        except (TypeError, ValueError):
            return "-"

    if "status" in info:
        status_box.info(info["status"])
    else:
        status_box.info("System active. Metrics available.")

    if mode_key == "pose":
        pose_status = str(info.get("PoseStatus", "-"))
        pose_conf = as_pct(info.get("PoseConf", 0.0))
        activity = str(info.get("Activity", "-"))
        activity_conf = as_pct(info.get("ActivityConf", 0.0))
        posture = str(info.get("Posture", "-"))

        pose_angles = info.get("PoseAngles", {}) or {}
        lk = as_angle(pose_angles.get("left_knee"))
        rk = as_angle(pose_angles.get("right_knee"))
        lh = as_angle(pose_angles.get("left_hip"))
        rh = as_angle(pose_angles.get("right_hip"))
        le = as_angle(pose_angles.get("left_elbow"))
        re = as_angle(pose_angles.get("right_elbow"))
        tl = as_angle(pose_angles.get("torso_lean"))

        pose_motion = info.get("PoseMotion", {}) or {}
        cadence = as_float(pose_motion.get("cadence"), digits=2)
        stride = as_float(pose_motion.get("stride_length"), digits=3)

        card(m1, "Activity", activity)
        card(m2, "Activity confidence", activity_conf)
        card(m3, "Posture", posture)
        card(m4, "Pose confidence", pose_conf)
        card(m5, "Knees (L/R)", f"{lk} / {rk}")
        card(m6, "Hips (L/R)", f"{lh} / {rh}")
        card(m7, "Elbows (L/R)", f"{le} / {re}")
        card(m8, "Torso lean | Cadence", f"{tl} deg | {cadence}")

        age_status_box.empty()
        pose_status_box.caption(f"Pose status: {pose_status} | Stride: {stride}")
    else:
        attention = info.get("Attention", "-")
        emotion = info.get("Emotion", "-")
        emotion_conf = info.get("EmotionConf", "-")
        blink_min = info.get("Blink/min", "-")
        blinks = info.get("Blinks", "-")
        yaw = info.get("Yaw", "-")
        pitch = info.get("Pitch", "-")
        roll = info.get("Roll", "-")
        gender = info.get("Gender", "-")
        age = info.get("Age", "-")
        age_gender_status = info.get("Age/Gender", "")

        card(m1, "Attention", attention)
        card(m2, "Emotion", emotion)
        card(m3, "Emotion confidence", emotion_conf)
        card(m4, "Blink/min", blink_min)
        card(m5, "Total blinks", blinks)
        card(m6, "Gender", gender)
        card(m7, "Age", age)
        card(m8, "Head pose (Yaw/Pitch/Roll)", f"{yaw} / {pitch} / {roll}")

        if age_gender_status:
            age_status_box.caption(f"Age/Gender status: {age_gender_status}")
        else:
            age_status_box.empty()

        pose_status_box.caption("Pose mode is disabled in Face analysis mode.")

    raw_box.write({**info, "AnalysisMode": mode_key})


# ---------------- Continuous Processing Loop ----------------
if st.session_state.cap is not None and st.session_state.running:
    cap = st.session_state.cap

    while st.session_state.running:
        ret, frame = cap.read()
        if not ret:
            st.session_state.running = False
            st.session_state.latest_info = {"status": "Finished processing video."}
            break

        st.session_state.frame_index += 1

        # Resize keeping aspect ratio
        h, w = frame.shape[:2]
        if w > 0:
            scale = resize_w / float(w)
            new_h = int(h * scale)
            frame = cv2.resize(frame, (resize_w, new_h))

        out, info = analyzer.analyze(frame, mode=st.session_state.analysis_mode)
        info["AnalysisMode"] = st.session_state.analysis_mode
        st.session_state.latest_info = info

        out = draw_info(out, info, mode=st.session_state.analysis_mode)

        # Show frame (BGR -> RGB)
        frame_box.image(out[:, :, ::-1], channels="RGB", use_container_width=True)

        # Progress + counter
        p = min(1.0, st.session_state.frame_index / st.session_state.total_frames)
        progress.progress(p)
        frame_counter.markdown(
            f'<div class="counter">Frame {st.session_state.frame_index} / {st.session_state.total_frames}</div>',
            unsafe_allow_html=True
        )

        render_metrics(info, st.session_state.analysis_mode)

        # Throttle display
        time.sleep(1 / max(1, fps_limit))


# ---------------- Update Right Panel (even when paused) ----------------
info = st.session_state.latest_info

render_metrics(info, st.session_state.analysis_mode)

# If video is loaded but not running, show frame counter/progress as well
if st.session_state.cap is not None and not st.session_state.running:
    p = min(1.0, st.session_state.frame_index / max(1, st.session_state.total_frames))
    progress.progress(p)
    frame_counter.markdown(
        f'<div class="counter">Frame {st.session_state.frame_index} / {st.session_state.total_frames}</div>',
        unsafe_allow_html=True
    )

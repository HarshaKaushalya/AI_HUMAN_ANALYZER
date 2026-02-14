import numpy as np
import cv2
import math

# A simple 3D face model (nose, chin, eye corners, mouth corners)
MODEL_3D = np.array([
    (0.0, 0.0, 0.0),          # Nose tip
    (0.0, -63.6, -12.5),      # Chin
    (-43.3, 32.7, -26.0),     # Left eye left corner
    (43.3, 32.7, -26.0),      # Right eye right corner
    (-28.9, -28.9, -24.1),    # Left mouth corner
    (28.9, -28.9, -24.1),     # Right mouth corner
], dtype=np.float32)

# MediaPipe landmark indices (approx)
IDX_NOSE = 1
IDX_CHIN = 152
IDX_LEYE = 33
IDX_REYE = 263
IDX_LMOUTH = 61
IDX_RMOUTH = 291

def estimate_pose(pts2d, frame_shape):
    h, w = frame_shape[:2]
    image_points = np.array([
        pts2d[IDX_NOSE],
        pts2d[IDX_CHIN],
        pts2d[IDX_LEYE],
        pts2d[IDX_REYE],
        pts2d[IDX_LMOUTH],
        pts2d[IDX_RMOUTH],
    ], dtype=np.float32)

    focal = w
    cam_matrix = np.array([
        [focal, 0, w/2],
        [0, focal, h/2],
        [0, 0, 1]
    ], dtype=np.float32)

    dist = np.zeros((4, 1), dtype=np.float32)

    ok, rvec, tvec = cv2.solvePnP(
        MODEL_3D, image_points, cam_matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return None

    R, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(R[0,0]*R[0,0] + R[1,0]*R[1,0])

    pitch = math.degrees(math.atan2(-R[2,0], sy))
    yaw   = math.degrees(math.atan2(R[1,0], R[0,0]))
    roll  = math.degrees(math.atan2(R[2,1], R[2,2]))

    return {"yaw": yaw, "pitch": pitch, "roll": roll, "rvec": rvec, "tvec": tvec}

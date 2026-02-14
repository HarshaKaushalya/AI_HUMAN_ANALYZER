import numpy as np

def _dist(a, b):
    return np.linalg.norm(a - b)

def eye_aspect_ratio(eye_pts):
    # eye_pts shape: (6,2) using standard 6-point eye
    A = _dist(eye_pts[1], eye_pts[5])
    B = _dist(eye_pts[2], eye_pts[4])
    C = _dist(eye_pts[0], eye_pts[3])
    return (A + B) / (2.0 * C + 1e-6)

class BlinkCounter:
    def __init__(self, ear_thresh=0.20, consec_frames=2):
        self.ear_thresh = ear_thresh
        self.consec_frames = consec_frames
        self.counter = 0
        self.total = 0
        self.is_closed = False

    def update(self, ear):
        if ear < self.ear_thresh:
            self.counter += 1
        else:
            if self.counter >= self.consec_frames:
                self.total += 1
            self.counter = 0
        return self.total

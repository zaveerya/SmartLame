import os
import cv2
import numpy as np

NAMES = [
    "flow_mag_mean", "flow_mag_std", "flow_mag_p90",
    "vx_abs_mean", "vy_abs_mean", "vy_vx_ratio",
    "upper_body_bob_std", "lower_leg_motion_mean", "leg_to_body_motion_ratio",
    "left_right_motion_asym", "stride_periodicity_peak", "motion_jerk_std",
]


def video_meta(path: str) -> list[float]:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    size = os.path.getsize(path) if os.path.exists(path) else 0
    return [float(frames), float(fps), float(size)]


def extract(path: str, max_frames: int = 120) -> list[float]:
    """Extract gait-focused optical-flow features resistant to clip-length bias."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, total // max_frames) if total > max_frames else 1

    prev = None
    mags, vxs, vys = [], [], []
    upper_vy, lower_mag, lr_asym = [], [], []

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step != 0:
            idx += 1
            continue
        idx += 1

        small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            vx, vy = flow[..., 0], flow[..., 1]
            mag = np.hypot(vx, vy)

            mags.append(float(np.mean(mag)))
            vxs.append(float(np.mean(np.abs(vx))))
            vys.append(float(np.mean(np.abs(vy))))

            upper_vy.append(float(np.mean(vy[:60, :])))
            lower_mag.append(float(np.mean(mag[60:, :])))

            left_m = float(np.mean(mag[:, :80]))
            right_m = float(np.mean(mag[:, 80:]))
            lr_asym.append(abs(left_m - right_m) / (left_m + right_m + 1e-6))

        prev = gray

    cap.release()

    if len(mags) < 4:
        return [0.0] * len(NAMES)

    mags_arr = np.array(mags, dtype=np.float32)
    upper_arr = np.array(upper_vy, dtype=np.float32)
    lower_arr = np.array(lower_mag, dtype=np.float32)

    centered = lower_arr - np.mean(lower_arr)
    denom = float(np.sum(centered ** 2)) + 1e-6
    ac = np.correlate(centered, centered, mode="full")[len(centered) - 1:] / denom
    periodicity = float(np.max(ac[2:min(len(ac), 30)])) if len(ac) > 4 else 0.0

    jerk = float(np.std(np.diff(mags_arr)))

    return [
        float(np.mean(mags_arr)),
        float(np.std(mags_arr)),
        float(np.percentile(mags_arr, 90)),
        float(np.mean(vxs)),
        float(np.mean(vys)),
        float(np.mean(vys)) / (float(np.mean(vxs)) + 1e-6),
        float(np.std(upper_arr)),
        float(np.mean(lower_arr)),
        float(np.mean(lower_arr)) / (float(np.std(upper_arr)) + 1e-6),
        float(np.mean(lr_asym)),
        periodicity,
        jerk,
    ]

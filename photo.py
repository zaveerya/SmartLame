import cv2
import numpy as np


def decode(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes.")
    return img


def photo_features(img: np.ndarray) -> np.ndarray:
    """Extract multi-scale HOG + bilateral posture asymmetry + color/texture stats."""
    resized = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    hog_coarse = cv2.HOGDescriptor((128, 128), (32, 32), (16, 16), (16, 16), 9).compute(gray_eq).ravel()
    hog_fine = cv2.HOGDescriptor((128, 128), (16, 16), (16, 16), (8, 8), 9).compute(gray_eq).ravel()

    gx = cv2.Sobel(gray_eq, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_eq, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    left_energy = float(np.mean(mag[:, :64]))
    right_energy = float(np.mean(mag[:, 64:]))
    lower_energy = float(np.mean(mag[64:, :]))
    upper_energy = float(np.mean(mag[:64, :]))
    asym_feats = np.array([
        left_energy / (right_energy + 1e-6),
        lower_energy / (upper_energy + 1e-6),
        float(np.mean(np.abs(gx))) / (float(np.mean(np.abs(gy))) + 1e-6),
        float(np.std(gray_eq)),
    ], dtype=np.float32)

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hsv_stats = np.concatenate([hsv.mean(axis=(0, 1)), hsv.std(axis=(0, 1))]).astype(np.float32)

    return np.concatenate([hog_coarse, hog_fine, asym_feats, hsv_stats])

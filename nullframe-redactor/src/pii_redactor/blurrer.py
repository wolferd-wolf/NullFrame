from __future__ import annotations

import cv2
import numpy as np

from .detectors import clamp_box, expand_box
from .schema import BlurMode


def apply_blur(frame: np.ndarray, box_xyxy: list[int], mode: BlurMode = "gaussian", pad_pct: float = 0.12) -> np.ndarray:
    """Apply blur/pixelate in-place to an expanded box region. Returns frame."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = expand_box(box_xyxy, w, h, pad_pct=pad_pct)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return frame
    rh, rw = roi.shape[:2]
    if mode == "pixelate":
        # Pixelation: downscale then upscale with nearest neighbor
        block = max(8, min(rw, rh) // 10)
        small_w = max(1, rw // block)
        small_h = max(1, rh // block)
        small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
        frame[y1:y2, x1:x2] = pixelated
    else:
        # Gaussian blur. Kernel must be odd and > 0.
        k = max(31, (min(rw, rh) // 3) | 1)  # make odd
        k = min(k, 151)  # cap
        if k % 2 == 0:
            k += 1
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return frame


def redact_frame(frame: np.ndarray, boxes: list[list[int]], mode: BlurMode = "gaussian", pad_pct: float = 0.12) -> np.ndarray:
    for box in boxes:
        apply_blur(frame, box, mode=mode, pad_pct=pad_pct)
    return frame


def motion_blur_score(frame: np.ndarray) -> float:
    """Lower variance of Laplacian => blurrier/more motion blur."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

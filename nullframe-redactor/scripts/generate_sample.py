#!/usr/bin/env python3
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


def make_face_sprite(size: int = 160) -> np.ndarray:
    """Create a simple face-like sprite that YuNet can often detect."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:] = (40, 40, 40)
    # face oval
    cv2.ellipse(img, (size // 2, size // 2), (size // 3, int(size * 0.42)), 0, 0, 360, (180, 200, 230), -1)
    # eyes
    cv2.circle(img, (size // 2 - 22, size // 2 - 18), 8, (255, 255, 255), -1)
    cv2.circle(img, (size // 2 + 22, size // 2 - 18), 8, (255, 255, 255), -1)
    cv2.circle(img, (size // 2 - 22, size // 2 - 18), 3, (30, 30, 30), -1)
    cv2.circle(img, (size // 2 + 22, size // 2 - 18), 3, (30, 30, 30), -1)
    # eyebrows
    cv2.line(img, (size // 2 - 35, size // 2 - 35), (size // 2 - 10, size // 2 - 40), (60, 60, 60), 2)
    cv2.line(img, (size // 2 + 10, size // 2 - 40), (size // 2 + 35, size // 2 - 35), (60, 60, 60), 2)
    # nose
    cv2.line(img, (size // 2, size // 2 - 10), (size // 2 - 5, size // 2 + 15), (120, 140, 160), 2)
    # mouth
    cv2.ellipse(img, (size // 2, size // 2 + 35), (25, 10), 0, 0, 180, (80, 80, 160), 2)
    return img


def overlay_rgba(frame: np.ndarray, sprite: np.ndarray, x: int, y: int) -> None:
    h, w = frame.shape[:2]
    sh, sw = sprite.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w, x + sw), min(h, y + sh)
    if x2 <= x1 or y2 <= y1:
        return
    sx1, sy1 = x1 - x, y1 - y
    sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)
    frame[y1:y2, x1:x2] = sprite[sy1:sy2, sx1:sx2]


def draw_plate(frame: np.ndarray, x: int, y: int, w: int = 140, h: int = 40) -> tuple[int, int, int, int]:
    cv2.rectangle(frame, (x, y), (x + w, y + h), (240, 240, 240), -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (20, 20, 20), 2)
    cv2.putText(frame, "AB12CD", (x + 8, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    return (x, y, x + w, y + h)


def draw_screen(frame: np.ndarray, x: int, y: int, w: int = 220, h: int = 140) -> tuple[int, int, int, int]:
    cv2.rectangle(frame, (x, y), (x + w, y + h), (30, 30, 35), -1)
    cv2.rectangle(frame, (x + 6, y + 6), (x + w - 6, y + h - 20), (70, 140, 220), -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (90, 90, 90), 2)
    # stand
    cv2.rectangle(frame, (x + w // 2 - 15, y + h), (x + w // 2 + 15, y + h + 20), (70, 70, 70), -1)
    return (x, y, x + w, y + h)


def generate(output: Path, seconds: int = 10, fps: int = 30, width: int = 1280, height: int = 720) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not open VideoWriter")

    face = make_face_sprite(150)
    total = seconds * fps

    for i in range(total):
        t = i / fps
        frame = np.full((height, width, 3), (45, 55, 50), dtype=np.uint8)

        # background: road-ish scene
        cv2.rectangle(frame, (0, height // 2), (width, height), (60, 60, 60), -1)
        for lane_y in range(height // 2 + 40, height, 80):
            for lx in range(0, width, 120):
                off = int((t * 120) % 120)
                cv2.rectangle(frame, (lx - off, lane_y), (lx - off + 60, lane_y + 8), (200, 200, 200), -1)

        # moving "vehicle" (car-like rectangle) with plate
        car_x = int(100 + (i * 6) % (width - 300))
        car_y = 380
        cv2.rectangle(frame, (car_x, car_y), (car_x + 260, car_y + 120), (50, 80, 180), -1)
        cv2.rectangle(frame, (car_x + 20, car_y - 40), (car_x + 180, car_y), (60, 90, 190), -1)
        cv2.circle(frame, (car_x + 50, car_y + 120), 28, (20, 20, 20), -1)
        cv2.circle(frame, (car_x + 210, car_y + 120), 28, (20, 20, 20), -1)
        plate_x = car_x + 70
        plate_y = car_y + 70
        draw_plate(frame, plate_x, plate_y, 120, 36)

        # moving screen / monitor on left
        screen_x = 80 + int(30 * math.sin(t * 1.5))
        screen_y = 120 + int(10 * math.cos(t * 1.2))
        draw_screen(frame, screen_x, screen_y, 220, 140)

        # moving face sprite on right
        face_x = 900 + int(80 * math.sin(t * 2.0))
        face_y = 80 + int(40 * math.cos(t * 1.3))
        overlay_rgba(frame, face, face_x, face_y)

        # motion blur segment (seconds 6-7): apply heavy blur to simulate motion blur
        if 6.0 <= t <= 7.0:
            frame = cv2.GaussianBlur(frame, (31, 31), 0)
            cv2.putText(frame, "MOTION BLUR SEGMENT", (420, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)

        cv2.putText(frame, f"t={t:.2f}s f={i}", (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)

        writer.write(frame)

    writer.release()
    return output


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--output", default="eval_data/synthetic_sample.mp4")
    p.add_argument("--seconds", type=int, default=10)
    args = p.parse_args()
    out = generate(Path(args.output), seconds=args.seconds)
    print(out)

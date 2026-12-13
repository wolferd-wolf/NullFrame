from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

# COCO class ids (0-based) for YOLOv8n
COCO_SCREEN_IDS = {62: "tv", 63: "laptop", 67: "cell phone"}
COCO_VEHICLE_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass
class RawDetection:
    class_name: str
    confidence: float
    bbox_xyxy: list[float]  # [x1,y1,x2,y2] in original frame coords


def clamp_box(box: list[float], w: int, h: int) -> list[int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(round(x1)), w - 1))
    y1 = max(0, min(int(round(y1)), h - 1))
    x2 = max(0, min(int(round(x2)), w - 1))
    y2 = max(0, min(int(round(y2)), h - 1))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1)
    return [x1, y1, x2, y2]


def expand_box(box: list[int], w: int, h: int, pad_pct: float = 0.12) -> list[int]:
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    px = bw * pad_pct
    py = bh * pad_pct
    return clamp_box([x1 - px, y1 - py, x2 + px, y2 + py], w, h)


def iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def nms(detections: list[RawDetection], iou_thresh: float = 0.45) -> list[RawDetection]:
    """Class-aware NMS."""
    by_class: dict[str, list[RawDetection]] = {}
    for d in detections:
        by_class.setdefault(d.class_name, []).append(d)
    kept: list[RawDetection] = []
    for cls, dets in by_class.items():
        dets = sorted(dets, key=lambda x: x.confidence, reverse=True)
        while dets:
            best = dets.pop(0)
            kept.append(best)
            dets = [d for d in dets if iou(best.bbox_xyxy, d.bbox_xyxy) < iou_thresh]
    return kept


def letterbox(image: np.ndarray, new_size: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize so max(w,h) == new_size, pad to square. Returns (img, scale, (pad_x, pad_y))."""
    h, w = image.shape[:2]
    scale = new_size / max(w, h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_size, new_size, 3), 114, dtype=np.uint8)
    pad_x = (new_size - nw) // 2
    pad_y = (new_size - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return canvas, scale, (pad_x, pad_y)


def unletterbox_box(box: list[float], scale: float, pad: tuple[int, int], orig_w: int, orig_h: int) -> list[float]:
    pad_x, pad_y = pad
    x1, y1, x2, y2 = box
    x1 = (x1 - pad_x) / scale
    x2 = (x2 - pad_x) / scale
    y1 = (y1 - pad_y) / scale
    y2 = (y2 - pad_y) / scale
    return [max(0, x1), max(0, y1), min(orig_w - 1, x2), min(orig_h - 1, y2)]


class YuNetFaceDetector:
    def __init__(self, model_path: Path, conf_threshold: float = 0.42, nms_thresh: float = 0.3, top_k: int = 5000):
        # Floor enforced per spec: max(conf_low, 0.42)
        self.conf_threshold = max(conf_threshold, 0.65)
        self.detector = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), self.conf_threshold, nms_thresh, top_k
        )

    def detect(self, frame: np.ndarray) -> list[RawDetection]:
        h, w = frame.shape[:2]
        # YuNet takes the full image size; we cap inference by downscaling then scaling boxes back.
        max_dim = max(w, h)
        scale = 640 / max_dim if max_dim > 640 else 1.0
        if scale != 1.0:
            inf = cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LINEAR)
        else:
            inf = frame
        ih, iw = inf.shape[:2]
        self.detector.setInputSize((iw, ih))
        _, faces = self.detector.detect(inf)
        out: list[RawDetection] = []
        if faces is None:
            return out
        for f in faces:
            # f: x, y, w, h, score, ...landmarks
            x, y, bw, bh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
            score = float(f[-1]) if len(f) > 4 else float(f[4])
            if score < self.conf_threshold:
                continue
            box = [x / scale, y / scale, (x + bw) / scale, (y + bh) / scale]
            out.append(RawDetection("face", score, box))
        return out


class YoloOnnxDetector:
    def __init__(self, model_path: Path, class_map: dict[int, str], conf_threshold: float = 0.30):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        inp_shape = inp.shape
        # expect [1,3,H,W] usually 640
        self.input_size = int(inp_shape[-1]) if isinstance(inp_shape[-1], int) else 640
        # handle float16 models
        self.input_dtype = np.float16 if 'float16' in inp.type.lower() else np.float32
        self.class_map = class_map
        self.conf_threshold = conf_threshold
        # detect whether output is (1,84,8400) or (1,8400,84)
        out_shape = self.session.get_outputs()[0].shape
        self.output_channels_first = True
        if len(out_shape) == 3:
            a, b = out_shape[1], out_shape[2]
            if isinstance(a, int) and isinstance(b, int):
                # If second dim is huge (25200) it's channel-last (N boxes). If second is small (84/85) it's channels-first.
                self.output_channels_first = a < b

    def detect(self, frame: np.ndarray) -> list[RawDetection]:
        orig_h, orig_w = frame.shape[:2]
        img, scale, pad = letterbox(frame, self.input_size)
        blob = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, 0).astype(self.input_dtype)
        outputs = self.session.run(None, {self.input_name: blob})
        pred = outputs[0]
        if pred.ndim == 3:
            pred = pred[0]
        if self.output_channels_first:
            # (C, N) -> (N, C)
            pred = pred.T
        # pred: (N, 4+num_classes) or (N, 4+1+num_classes) (YOLOv5 w/ objectness)
        if pred.shape[1] < 6:
            return []
        boxes_xywh = pred[:, :4]
        rest = pred[:, 4:]
        # YOLOv5-style: [obj, cls0..clsN] -> 1 + num_classes
        # YOLOv8-style: [cls0..clsN] -> num_classes
        # Heuristic: if rest has 81 cols (1+80) treat as obj+classes; if 80 treat as classes only.
        # Also handle single-class (plate) models: 2 cols => obj+1, 1 col => 1 class.
        if rest.shape[1] == len(self.class_map) or rest.shape[1] == 80 or rest.shape[1] == 1:
            # no objectness column
            class_scores = rest
            class_ids = np.argmax(class_scores, axis=1)
            scores = class_scores[np.arange(len(class_ids)), class_ids]
        else:
            # assume first column is objectness
            obj = rest[:, 0]
            class_scores = rest[:, 1:]
            class_ids = np.argmax(class_scores, axis=1)
            cls_scores = class_scores[np.arange(len(class_ids)), class_ids]
            scores = obj * cls_scores
        out: list[RawDetection] = []
        for i in range(len(scores)):
            score = float(scores[i])
            if score < self.conf_threshold:
                continue
            cls_id = int(class_ids[i])
            if cls_id not in self.class_map:
                continue
            cx, cy, bw, bh = [float(v) for v in boxes_xywh[i]]
            x1 = cx - bw / 2
            y1 = cy - bh / 2
            x2 = cx + bw / 2
            y2 = cy + bh / 2
            box = unletterbox_box([x1, y1, x2, y2], scale, pad, orig_w, orig_h)
            out.append(RawDetection(self.class_map[cls_id], score, box))
        return out


class PlateHeuristicDetector:
    """Fallback: look for plate-like rectangles inside vehicle ROIs."""

    def detect(self, frame: np.ndarray, vehicle_boxes: list[list[int]], conf: float = 0.78) -> list[RawDetection]:
        out: list[RawDetection] = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for (vx1, vy1, vx2, vy2) in vehicle_boxes:
            # focus on lower 70% of vehicle (plates are usually lower)
            ry1 = vy1 + int((vy2 - vy1) * 0.3)
            roi = gray[ry1:vy2, vx1:vx2]
            if roi.size == 0 or roi.shape[0] < 20 or roi.shape[1] < 20:
                continue
            roi_blur = cv2.bilateralFilter(roi, 7, 50, 50)
            edges = cv2.Canny(roi_blur, 60, 180)
            edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
            contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if w < 25 or h < 10:
                    continue
                aspect = w / max(h, 1)
                if not (2.2 <= aspect <= 6.0):
                    continue
                area = w * h
                roi_area = roi.shape[0] * roi.shape[1]
                if area < 0.004 * roi_area or area > 0.25 * roi_area:
                    continue
                # simple edge density check
                patch = edges[y:y + h, x:x + w]
                density = float(np.count_nonzero(patch)) / float(area)
                if density < 0.05:
                    continue
                box = [float(vx1 + x), float(ry1 + y), float(vx1 + x + w), float(ry1 + y + h)]
                out.append(RawDetection("license_plate", conf, box))
        # de-dup heuristic boxes
        return nms(out, iou_thresh=0.3)


class DetectorSuite:
    def __init__(
        self,
        models_dir: Path,
        conf_low: float = 0.30,
        conf_auto: float = 0.65,
    ):
        self.conf_low = conf_low
        self.conf_auto = conf_auto
        self.face_floor = max(conf_low, 0.65)
        self.models_dir = models_dir

        face_path = models_dir / "face_detection_yunet_2023mar.onnx"
        if not face_path.exists():
            raise FileNotFoundError(f"Missing face model: {face_path}")
        self.face = YuNetFaceDetector(face_path, conf_threshold=self.face_floor)

        # General COCO model for screens/vehicles
        coco_path = None
        for name in ["yolov8n.onnx", "yolov10n.onnx", "yolov8n_coco.onnx", "yolov5n.onnx", "yolo11n.onnx"]:
            p = models_dir / name
            if p.exists():
                coco_path = p
                break
        if coco_path is None:
            raise FileNotFoundError(
                f"Missing COCO YOLO model in {models_dir}. Expected yolov8n.onnx or yolov10n.onnx"
            )
        class_map = {}
        class_map.update({k: "screen" for k in COCO_SCREEN_IDS.keys()})
        class_map.update({k: "vehicle" for k in COCO_VEHICLE_IDS.keys()})
        self.coco = YoloOnnxDetector(coco_path, class_map=class_map, conf_threshold=self.conf_low)

        # Optional plate model (single-class)
        plate_path = None
        for name in ["license_plate_yolo11n.onnx", "license_plate_detector.onnx", "yolov8n_license_plate.onnx", "plate_yolov8n.onnx"]:
            p = models_dir / name
            if p.exists():
                plate_path = p
                break
        self.plate: YoloOnnxDetector | None = None
        if plate_path:
            # single-class model: class 0 -> license_plate
            self.plate = YoloOnnxDetector(plate_path, class_map={0: "license_plate"}, conf_threshold=max(self.conf_low, 0.50))
        self.plate_fallback = PlateHeuristicDetector()

    def detect(self, frame: np.ndarray) -> list[RawDetection]:
        h, w = frame.shape[:2]
        dets: list[RawDetection] = []

        # Faces
        dets.extend(self.face.detect(frame))

        # Screens / vehicles
        coco_dets = self.coco.detect(frame)
        dets.extend(coco_dets)

        # License plates: run model on full frame and also fallback inside vehicle ROIs
        vehicle_boxes = [clamp_box(d.bbox_xyxy, w, h) for d in coco_dets if d.class_name == "vehicle"]
        plate_dets: list[RawDetection] = []
        if self.plate is not None:
            plate_dets.extend(self.plate.detect(frame))
        # fallback heuristic if model missing or no plates found
        if not plate_dets and vehicle_boxes:
            plate_dets.extend(self.plate_fallback.detect(frame, vehicle_boxes))
        dets.extend(plate_dets)

        # Apply per-class confidence floors (face floor already enforced but keep safe)
        filtered: list[RawDetection] = []
        for d in dets:
            floor = self.face_floor if d.class_name == "face" else self.conf_low
            if d.confidence >= floor:
                filtered.append(d)

        return nms(filtered, iou_thresh=0.45)

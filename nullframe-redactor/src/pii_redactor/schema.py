from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Literal

DetectionClass = Literal["face", "screen", "vehicle", "license_plate"]
DetectionStatus = Literal["auto_redacted", "needs_qa"]
BlurMode = Literal["gaussian", "pixelate"]


@dataclass
class Detection:
    id: str
    class_name: DetectionClass
    confidence: float
    status: DetectionStatus
    bbox_xyxy: list[int]  # [x1, y1, x2, y2]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "class": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "status": self.status,
            "bbox_xyxy": [int(v) for v in self.bbox_xyxy],
        }


@dataclass
class FrameRecord:
    frame_idx: int
    timestamp_sec: float
    needs_qa: bool
    flag_reasons: list[str]
    detections: list[Detection]

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_sec": round(float(self.timestamp_sec), 4),
            "needs_qa": self.needs_qa,
            "flag_reasons": self.flag_reasons,
            "detections": [d.to_dict() for d in self.detections],
        }


def build_qa_review(
    *,
    video_path: str,
    width: int,
    height: int,
    fps: float,
    frame_count: int,
    blur_mode: BlurMode,
    frame_skip: int,
    frames: list[FrameRecord],
) -> dict[str, Any]:
    total = sum(len(f.detections) for f in frames)
    auto = sum(1 for f in frames for d in f.detections if d.status == "auto_redacted")
    needs_qa = sum(1 for f in frames for d in f.detections if d.status == "needs_qa")
    by_class: dict[str, int] = {}
    for f in frames:
        for d in f.detections:
            by_class[d.class_name] = by_class.get(d.class_name, 0) + 1
    return {
        "schema_version": "1.0",
        "video_metadata": {
            "source_video": video_path,
            "width": width,
            "height": height,
            "fps": round(float(fps), 4),
            "frame_count": frame_count,
            "duration_sec": round(frame_count / fps, 4) if fps else 0.0,
        },
        "redaction_config": {
            "blur_mode": blur_mode,
            "frame_skip": frame_skip,
            "confidence_auto": 0.72,
            "confidence_low": 0.30,
            "face_conf_floor": 0.65,
            "plate_conf_floor": 0.50,
            "padding_pct": 0.12,
        },
        "summary": {
            "frames_with_detections": sum(1 for f in frames if f.detections),
            "frames_needing_qa": sum(1 for f in frames if f.needs_qa),
            "total_detections": total,
            "auto_redacted": auto,
            "needs_qa": needs_qa,
            "by_class": by_class,
        },
        "frames": [f.to_dict() for f in frames],
    }

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
from rich.console import Console

from .blurrer import motion_blur_score, redact_frame
from .detectors import DetectorSuite, RawDetection, clamp_box, nms
from .schema import BlurMode, Detection, FrameRecord, build_qa_review

console = Console()


def _match_detections(
    prev: list[RawDetection], curr: list[RawDetection], iou_thresh: float = 0.3
) -> list[tuple[RawDetection | None, RawDetection | None]]:
    """Greedy match by same class and highest IoU. Returns list of (prev, curr) pairs."""
    from .detectors import iou

    pairs: list[tuple[RawDetection | None, RawDetection | None]] = []
    used_curr: set[int] = set()
    for p in prev:
        best_j = None
        best_iou = iou_thresh
        for j, c in enumerate(curr):
            if j in used_curr or c.class_name != p.class_name:
                continue
            score = iou(p.bbox_xyxy, c.bbox_xyxy)
            if score > best_iou:
                best_iou = score
                best_j = j
        if best_j is not None:
            used_curr.add(best_j)
            pairs.append((p, curr[best_j]))
        else:
            pairs.append((p, None))
    for j, c in enumerate(curr):
        if j not in used_curr:
            pairs.append((None, c))
    return pairs


def _lerp_box(a: list[float], b: list[float], t: float) -> list[float]:
    return [a[i] + (b[i] - a[i]) * t for i in range(4)]


def _interpolate(
    prev: list[RawDetection], curr: list[RawDetection], t: float
) -> list[RawDetection]:
    """Interpolate boxes at fraction t in [0,1] between prev and curr keyframes."""
    if t <= 0.0:
        return prev
    if t >= 1.0:
        return curr
    pairs = _match_detections(prev, curr)
    out: list[RawDetection] = []
    for p, c in pairs:
        if p is not None and c is not None:
            box = _lerp_box(p.bbox_xyxy, c.bbox_xyxy, t)
            conf = p.confidence + (c.confidence - p.confidence) * t
            out.append(RawDetection(c.class_name, conf, box))
        elif c is not None:
            # new detection - only show from midpoint onward to avoid ghosting
            if t >= 0.5:
                out.append(c)
        else:
            # disappearing detection - show until midpoint
            if t <= 0.5:
                out.append(p)  # type: ignore[arg-type]
    return out


def _route_detections(
    dets: list[RawDetection],
    frame_w: int,
    frame_h: int,
    conf_auto: float,
    conf_low: float,
    face_floor: float,
) -> list[Detection]:
    routed: list[Detection] = []
    for i, d in enumerate(dets):
        is_pii = d.class_name in ("face", "license_plate")
        floor = face_floor if d.class_name == "face" else (0.50 if d.class_name == "license_plate" else conf_low)
        if d.confidence < floor:
            continue
        if is_pii:
            status = "auto_redacted" if d.confidence >= conf_auto else "needs_qa"
        else:
            # Context detections (vehicle/screen) are logged but do not create QA work.
            status = "auto_redacted"
        box = clamp_box(d.bbox_xyxy, frame_w, frame_h)
        routed.append(
            Detection(
                id=f"det_{i:04d}",
                class_name=d.class_name,  # type: ignore[arg-type]
                confidence=float(d.confidence),
                status=status,  # type: ignore[arg-type]
                bbox_xyxy=box,
            )
        )
    return routed


def _assign_ids(dets: list[Detection], frame_idx: int) -> list[Detection]:
    # stable-ish per-frame ids
    out = []
    for i, d in enumerate(dets):
        d.id = f"f{frame_idx:06d}_d{i:02d}_{d.class_name}"
        out.append(d)
    return out


@dataclass
class PipelineResult:
    output_video: Path
    qa_json: Path
    frames_processed: int
    total_frames: int
    elapsed_sec: float
    peak_rss_mb: float | None
    summary: dict[str, Any]


def _get_peak_rss_mb() -> float | None:
    try:
        import resource

        # ru_maxrss is KB on Linux, bytes on macOS
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # On Linux it's kilobytes
        return rss / 1024.0
    except Exception:
        return None


def _transcode_to_h264(input_path: Path, output_path: Path) -> None:
    """Ensure browser-playable H.264/yuv420p + faststart."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        # fallback: if transcode fails, keep the original
        console.print(f"[yellow]ffmpeg transcode warning, keeping intermediate: {proc.stderr[-400:]}[/yellow]")
        if not output_path.exists():
            import shutil

            shutil.copy2(input_path, output_path)


def run_pipeline(
    *,
    input_video: Path,
    output_dir: Path,
    models_dir: Path,
    blur_mode: BlurMode = "gaussian",
    frame_skip: int = 1,
    conf_low: float = 0.30,
    conf_auto: float = 0.72,
    motion_blur_threshold: float = 80.0,
) -> PipelineResult:
    import time

    if frame_skip < 1:
        raise ValueError("frame_skip must be >= 1")

    output_dir.mkdir(parents=True, exist_ok=True)
    suite = DetectorSuite(models_dir=models_dir, conf_low=conf_low, conf_auto=conf_auto)
    face_floor = suite.face_floor

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    stem = input_video.stem
    intermediate_path = output_dir / f"{stem}_redacted.tmp.mp4"
    output_video = output_dir / f"{stem}_redacted.mp4"
    qa_json_path = output_dir / "qa_review.json"

    # Use mp4v for intermediate; final transcode will make it H.264 browser-playable.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(intermediate_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not open VideoWriter")

    frame_records: list[FrameRecord] = []
    buffer: list[tuple[int, np.ndarray, float]] = []  # (frame_idx, frame, sharpness)
    prev_key_dets: list[RawDetection] = []
    last_key_dets: list[RawDetection] = []
    last_key_idx: int | None = None

    t0 = time.perf_counter()
    processed = 0
    frame_idx = 0

    def flush_buffer(next_key_idx: int | None, next_key_dets: list[RawDetection] | None) -> None:
        nonlocal processed
        if not buffer:
            return
        # buffer includes the keyframe at start (index 0 of this group) and following skipped frames
        key_idx, key_frame, key_sharp = buffer[0]
        # write keyframe
        _emit_frame(key_idx, key_frame, key_sharp, prev_or_curr=last_key_dets, is_keyframe=True)
        # interpolate in-between
        for (bi, (fi, fr, sharp)) in enumerate(buffer[1:], start=1):
            if next_key_idx is not None and next_key_dets is not None and next_key_idx > key_idx:
                t = (fi - key_idx) / float(next_key_idx - key_idx)
                interp = _interpolate(last_key_dets, next_key_dets, t)
            else:
                # no next keyframe known (end of video): hold last detections with velocity extrapolation
                # compute velocity from prev_key_dets -> last_key_dets
                interp = _extrapolate(prev_key_dets, last_key_dets, key_idx, last_key_idx, fi)
            _emit_frame(fi, fr, sharp, prev_or_curr=interp, is_keyframe=False)
        buffer.clear()

    def _extrapolate(
        prev: list[RawDetection],
        curr: list[RawDetection],
        curr_k_idx: int,
        prev_k_idx: int | None,
        target_idx: int,
    ) -> list[RawDetection]:
        # Linear velocity interpolation/extrapolation: use (dx,dy) per matched detection.
        if not curr:
            return []
        if not prev or prev_k_idx is None or curr_k_idx == prev_k_idx:
            return curr
        dt = float(curr_k_idx - prev_k_idx)
        step = float(target_idx - curr_k_idx)
        pairs = _match_detections(prev, curr)
        out: list[RawDetection] = []
        for p, c in pairs:
            if p is not None and c is not None:
                dx = [(c.bbox_xyxy[i] - p.bbox_xyxy[i]) / dt * step for i in range(4)]
                box = [c.bbox_xyxy[i] + dx[i] for i in range(4)]
                out.append(RawDetection(c.class_name, c.confidence, box))
            elif c is not None:
                out.append(c)
            # drop disappeared
        return out

    def _emit_frame(
        fi: int,
        fr: np.ndarray,
        sharp: float,
        prev_or_curr: list[RawDetection],
        is_keyframe: bool,
    ) -> None:
        nonlocal processed
        routed = _route_detections(prev_or_curr, width, height, conf_auto, conf_low, face_floor)
        routed = _assign_ids(routed, fi)
        # blur all routed detections (both auto_redacted and needs_qa get blurred in video per spec)
        boxes_to_blur = [d.bbox_xyxy for d in routed]
        out_frame = redact_frame(fr, boxes_to_blur, mode=blur_mode, pad_pct=0.12)
        writer.write(out_frame)

        flag_reasons: list[str] = []
        if sharp < motion_blur_threshold:
            flag_reasons.append("motion_blur")
        # needs_qa ONLY when there is at least one uncertain PII detection (needs_qa status)
        # or a brief tracking interpolation gap. Do NOT flag frames with zero PII or only
        # high-confidence auto-redactions.
        uncertain_pii = any(d.status == "needs_qa" for d in routed)
        tracking_gap = ("tracking_gap" in flag_reasons)
        needs_qa = bool(uncertain_pii or tracking_gap)
        record = FrameRecord(
            frame_idx=fi,
            timestamp_sec=fi / fps if fps else 0.0,
            needs_qa=needs_qa,
            flag_reasons=flag_reasons,
            detections=routed,
        )
        # Store frames that have detections or explicit flags; skip empty clean frames.
        if routed or flag_reasons:
            frame_records.append(record)
        processed += 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        sharp = motion_blur_score(frame)
        is_key = (frame_idx % frame_skip == 0) or (last_key_idx is None)

        if is_key:
            # flush previous group (interpolating towards this keyframe)
            curr_dets = suite.detect(frame)
            # before flushing, we need to know current keyframe detections
            if buffer:
                flush_buffer(frame_idx, curr_dets)
            # start new group with this keyframe
            prev_key_dets = last_key_dets
            last_key_dets = curr_dets
            # but we defer emitting keyframe until we see next key or end (so we can interpolate forward)
            # Actually easier: emit keyframe now? No - then we can't interpolate buffer before it.
            # We already flushed buffer above using curr_dets as next key.
            # Now push current keyframe as start of new buffer.
            buffer = [(frame_idx, frame, sharp)]
            last_key_idx = frame_idx
        else:
            buffer.append((frame_idx, frame, sharp))

        frame_idx += 1
        if frame_idx % 100 == 0:
            console.print(f"[dim]processed {frame_idx}/{total_frames or '?'} frames...[/dim]")

    # flush remaining buffer (no next keyframe)
    if buffer:
        # Emit the keyframe (first in buffer) and extrapolate rest
        key_idx, key_frame, key_sharp = buffer[0]
        _emit_frame(key_idx, key_frame, key_sharp, prev_or_curr=last_key_dets, is_keyframe=True)
        for (fi, fr, sharp) in buffer[1:]:
            interp = _extrapolate(prev_key_dets, last_key_dets, key_idx, last_key_idx, fi)
            _emit_frame(fi, fr, sharp, prev_or_curr=interp, is_keyframe=False)
        buffer.clear()

    cap.release()
    writer.release()
    elapsed = time.perf_counter() - t0

    # Transcode to browser-playable H.264
    _transcode_to_h264(intermediate_path, output_video)
    try:
        if intermediate_path.exists() and intermediate_path != output_video:
            intermediate_path.unlink()
    except Exception:
        pass

    qa = build_qa_review(
        video_path=str(input_video),
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_idx,
        blur_mode=blur_mode,
        frame_skip=frame_skip,
        frames=frame_records,
    )
    qa_json_path.write_text(json.dumps(qa, indent=2), encoding="utf-8")

    peak_rss_mb = _get_peak_rss_mb()
    return PipelineResult(
        output_video=output_video,
        qa_json=qa_json_path,
        frames_processed=processed,
        total_frames=frame_idx,
        elapsed_sec=elapsed,
        peak_rss_mb=peak_rss_mb,
        summary=qa["summary"],
    )

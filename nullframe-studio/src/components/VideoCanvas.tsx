import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import type { Detection } from '../types/schema';

export interface VideoCanvasHandle { getVideo: () => HTMLVideoElement | null; }

interface Props {
  videoRef: React.MutableRefObject<HTMLVideoElement | null>;
  videoUrl: string;
  detections: Detection[];
  selectedDetectionId: string | null;
  drawMode: boolean;
  onSelectDetection: (id: string | null) => void;
  onAddDetection: (bbox: [number, number, number, number]) => void;
  onDeleteDetection: (id: string) => void;
}

interface DragState { startX: number; startY: number; curX: number; curY: number; active: boolean; }
function clamp(n: number, min: number, max: number) { return Math.max(min, Math.min(max, n)); }

const VideoCanvas = forwardRef<VideoCanvasHandle, Props>(function VideoCanvas(props, ref) {
  const { videoRef, videoUrl, detections, selectedDetectionId, drawMode, onSelectDetection, onAddDetection, onDeleteDetection } = props;
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [displaySize, setDisplaySize] = useState({ w: 0, h: 0 });
  const [drag, setDrag] = useState<DragState | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  useImperativeHandle(ref, () => ({ getVideo: () => videoRef.current }), [videoRef]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    const update = () => {
      const w = video.clientWidth;
      const h = video.clientHeight;
      if (w > 0 && h > 0) setDisplaySize({ w, h });
    };
    update();
    const ro = new ResizeObserver(() => update());
    ro.observe(video);
    video.addEventListener('loadedmetadata', update);
    video.addEventListener('resize', update);
    window.addEventListener('resize', update);
    return () => {
      ro.disconnect();
      video.removeEventListener('loadedmetadata', update);
      video.removeEventListener('resize', update);
      window.removeEventListener('resize', update);
    };
  }, [videoRef, videoUrl]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;
    const w = displaySize.w;
    const h = displaySize.h;
    if (w <= 0 || h <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const vw = video.videoWidth || w;
    const vh = video.videoHeight || h;
    const sx = w / vw;
    const sy = h / vh;
    const toCanvas = (bbox: [number, number, number, number]) => {
      const [x1, y1, x2, y2] = bbox;
      return { x: x1 * sx, y: y1 * sy, w: (x2 - x1) * sx, h: (y2 - y1) * sy };
    };

    for (const det of detections) {
      const r = toCanvas(det.bbox_xyxy);
      const isSelected = det.id === selectedDetectionId;
      const isHovered = det.id === hoveredId;
      const isPii = det.class === 'face' || det.class === 'license_plate';
      const color = isPii ? '#f59e0b' : '#38bdf8';
      // crisp 1.5px boxes
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = isSelected ? 2 : 1.5;
      ctx.setLineDash(isPii ? [] : [4, 3]);
      ctx.strokeRect(r.x + 0.5, r.y + 0.5, r.w, r.h);
      ctx.setLineDash([]);

      // compact micro-tag; full label only on hover/selected
      const shortClass = det.class === 'license_plate' ? 'LP' : det.class === 'face' ? 'FACE' : det.class === 'vehicle' ? 'VEH' : 'SCR';
      const micro = `${shortClass} ${det.confidence.toFixed(2)}`;
      const full = `${shortClass} ${det.confidence.toFixed(2)} ${det.status}${det.source === 'manual' ? ' manual' : ''}`;
      const label = (isSelected || isHovered) ? full : micro;
      ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
      const metrics = ctx.measureText(label);
      const lh = 14;
      const lw = metrics.width + 6;
      const ly = Math.max(0, r.y - lh - 1);
      // small tag background (subtle, not oversized opaque pill)
      ctx.fillStyle = isPii ? 'rgba(245,158,11,0.85)' : 'rgba(56,189,248,0.8)';
      ctx.fillRect(r.x, ly, lw, lh);
      ctx.fillStyle = '#111417';
      ctx.fillText(label, r.x + 3, ly + 10);

      if (isSelected) {
        ctx.fillStyle = color;
        const hs = 4;
        const corners = [[r.x, r.y], [r.x + r.w, r.y], [r.x, r.y + r.h], [r.x + r.w, r.y + r.h]];
        for (const [cx, cy] of corners) ctx.fillRect(cx - hs / 2, cy - hs / 2, hs, hs);
      }
      ctx.restore();
    }

    if (drag && drag.active) {
      const x = Math.min(drag.startX, drag.curX);
      const y = Math.min(drag.startY, drag.curY);
      const dw = Math.abs(drag.curX - drag.startX);
      const dh = Math.abs(drag.curY - drag.startY);
      ctx.save();
      ctx.strokeStyle = '#4B8BF5';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(x, y, dw, dh);
      ctx.restore();
    }
  }, [detections, displaySize, selectedDetectionId, hoveredId, drag, videoRef, videoUrl]);

  const getLocalPos = (e: React.MouseEvent) => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    return { x: clamp(e.clientX - rect.left, 0, rect.width), y: clamp(e.clientY - rect.top, 0, rect.height) };
  };

  const hitTest = (x: number, y: number): string | null => {
    const video = videoRef.current;
    if (!video) return null;
    const w = displaySize.w; const h = displaySize.h;
    const vw = video.videoWidth || w; const vh = video.videoHeight || h;
    const sx = w / vw; const sy = h / vh;
    for (let i = detections.length - 1; i >= 0; i--) {
      const d = detections[i];
      const [x1, y1, x2, y2] = d.bbox_xyxy;
      const rx = x1 * sx, ry = y1 * sy, rw = (x2 - x1) * sx, rh = (y2 - y1) * sy;
      if (x >= rx && x <= rx + rw && y >= ry && y <= ry + rh) return d.id;
    }
    return null;
  };

  const onMouseDown = (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    const pos = getLocalPos(e);
    const hit = hitTest(pos.x, pos.y);
    if (hit) { onSelectDetection(hit); setDrag(null); return; }
    onSelectDetection(null);
    if (!drawMode) return;
    setDrag({ startX: pos.x, startY: pos.y, curX: pos.x, curY: pos.y, active: true });
  };

  const onMouseMove = (e: React.MouseEvent) => {
    const pos = getLocalPos(e);
    if (drag && drag.active) { setDrag({ ...drag, curX: pos.x, curY: pos.y }); return; }
    setHoveredId(hitTest(pos.x, pos.y));
  };

  const onMouseUp = () => {
    if (!drag || !drag.active) return;
    const video = videoRef.current;
    const { startX, startY, curX, curY } = drag;
    setDrag(null);
    if (!video) return;
    const x = Math.min(startX, curX);
    const y = Math.min(startY, curY);
    const w = Math.abs(curX - startX);
    const h = Math.abs(curY - startY);
    if (w < 6 || h < 6) return;
    const vw = video.videoWidth || displaySize.w;
    const vh = video.videoHeight || displaySize.h;
    const sx = vw / displaySize.w;
    const sy = vh / displaySize.h;
    const bbox: [number, number, number, number] = [Math.round(x * sx), Math.round(y * sy), Math.round((x + w) * sx), Math.round((y + h) * sy)];
    onAddDetection(bbox);
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    if ((e.key === 'Delete' || e.key === 'Backspace') && selectedDetectionId) { e.preventDefault(); onDeleteDetection(selectedDetectionId); }
  };

  return (
    <div className="video-stage" ref={containerRef} tabIndex={0} onKeyDown={onKeyDown} style={{ outline: 'none' }}>
      <video ref={videoRef} src={videoUrl} controls={false} playsInline preload="metadata" />
      <canvas ref={canvasRef} className="overlay" style={{ width: displaySize.w, height: displaySize.h }}
        onMouseDown={onMouseDown} onMouseMove={onMouseMove} onMouseUp={onMouseUp} onMouseLeave={() => { if (drag?.active) onMouseUp(); setHoveredId(null); }} />
    </div>
  );
});

export default VideoCanvas;

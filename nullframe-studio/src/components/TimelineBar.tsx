import { useMemo, useRef } from 'react';
import type { ActionSegment, FrameRecord } from '../types/schema';

interface Props {
  fps: number;
  totalFrames: number;
  currentFrame: number;
  duration: number;
  qaFrames: FrameRecord[];
  actions: ActionSegment[];
  onSeek: (frame: number) => void;
}

function clamp(n: number, min: number, max: number) { return Math.max(min, Math.min(max, n)); }

function fmtTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) sec = 0;
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  const ms = Math.floor((sec % 1) * 1000);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${String(ms).padStart(3, '0')}`;
}

export default function TimelineBar({ fps, totalFrames, currentFrame, duration, qaFrames, actions, onSeek }: Props) {
  const barRef = useRef<HTMLDivElement | null>(null);
  const maxFrame = Math.max(1, totalFrames - 1);

  const markers = useMemo(() => {
    return qaFrames
      .filter((f) => f.needs_qa || f.detections.some((d) => d.status === 'needs_qa' || d.status === 'manual_added') || f.flag_reasons.length > 0)
      .map((f) => ({ frame: f.frame_idx, approved: !!f.approved }));
  }, [qaFrames]);

  const seekFromEvent = (e: React.MouseEvent) => {
    const bar = barRef.current;
    if (!bar) return;
    const rect = bar.getBoundingClientRect();
    const ratio = clamp((e.clientX - rect.left) / rect.width, 0, 1);
    onSeek(Math.round(ratio * maxFrame));
  };

  const onMouseDown = (e: React.MouseEvent) => {
    seekFromEvent(e);
    const onMove = (ev: MouseEvent) => {
      const bar = barRef.current;
      if (!bar) return;
      const rect = bar.getBoundingClientRect();
      const ratio = clamp((ev.clientX - rect.left) / rect.width, 0, 1);
      onSeek(Math.round(ratio * maxFrame));
    };
    const onUp = () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  const playheadPct = (currentFrame / maxFrame) * 100;
  const currentTime = currentFrame / (fps || 30);

  return (
    <div className="timeline-wrap">
      <div className="timeline-header">
        <div style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
          <span>TIMELINE</span>
          <span className="timeline-time">{fmtTime(currentTime)} / {fmtTime(duration || totalFrames / (fps || 30))}</span>
          <span className="mono" style={{ fontSize: 11, color: '#9AA3AD' }}>f {currentFrame}</span>
        </div>
        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
          <span style={{ color: '#F59E0B' }}>Amber: PII Review marker</span>
          <span style={{ color: '#60A5FA' }}>Blue: vehicle/context (overlay)</span>
          <span style={{ color: '#4B8BF5' }}>Blue bar: action segment</span>
        </div>
      </div>
      <div className="timeline-bar" ref={barRef} onMouseDown={onMouseDown}>
        {/* Review markers */}
        {markers.map((m) => {
          const left = (m.frame / maxFrame) * 100;
          return (
            <div
              key={`m-${m.frame}`}
              className={`timeline-qa-marker ${m.approved ? 'approved' : ''}`}
              style={{ left: `${left}%` }}
              title={`Frame ${m.frame}${m.approved ? ' (approved)' : ' (needs review)'}`}
            />
          );
        })}
        {/* Action segments */}
        {actions.map((a) => {
          const left = (a.start_frame / maxFrame) * 100;
          const width = (Math.max(1, a.end_frame - a.start_frame) / maxFrame) * 100;
          return (
            <div
              key={a.id}
              className="timeline-action"
              style={{ left: `${left}%`, width: `${Math.max(0.3, width)}%`, top: 26 + (parseInt(a.id.slice(-2), 36) % 2) * 10 }}
              title={`${a.verb} ${a.target_object} [${a.start_frame}-${a.end_frame}]`}
            >
              {a.verb} {a.target_object}
            </div>
          );
        })}
        {/* Playhead */}
        <div className="timeline-playhead" style={{ left: `${playheadPct}%` }} />
      </div>
      <div className="timeline-labels">
        <span>f0</span>
        <span>f{Math.floor(maxFrame / 4)}</span>
        <span>f{Math.floor(maxFrame / 2)}</span>
        <span>f{Math.floor((maxFrame * 3) / 4)}</span>
        <span>f{maxFrame}</span>
      </div>
    </div>
  );
}

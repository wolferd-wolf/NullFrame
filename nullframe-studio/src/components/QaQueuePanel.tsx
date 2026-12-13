import { Check, Trash2, X, MapPin } from 'lucide-react';
import type { Detection, FrameRecord } from '../types/schema';

interface ReviewSeed { frame_idx: number; label: string; note: string; }

interface Props {
  frames: FrameRecord[];
  currentFrame: number;
  selectedDetectionId: string | null;
  onSeek: (frame: number) => void;
  onSelectDetection: (id: string | null) => void;
  onApprove: (frameIdx: number) => void;
  onUnapprove: (frameIdx: number) => void;
  onDeleteDetection: (frameIdx: number, detId: string) => void;
  onUpdateDetection: (frameIdx: number, detId: string, patch: Partial<Detection>) => void;
  seededReviews?: ReviewSeed[];
}

function isPii(cls: string) { return cls === 'face' || cls === 'license_plate'; }

export default function QaQueuePanel(props: Props) {
  const { frames, currentFrame, selectedDetectionId, onSeek, onSelectDetection, onApprove, onUnapprove, onDeleteDetection, onUpdateDetection, seededReviews = [] } = props;

  const qaFrames = frames
    .filter((f) => f.needs_qa || f.approved || f.detections.some((d) => d.status === 'needs_qa' || d.status === 'manual_added' || d.source === 'manual') || f.flag_reasons.length > 0)
    .sort((a, b) => a.frame_idx - b.frame_idx);

  return (
    <>
      <div className="panel-section-title">Pre-seeded Review Points</div>
      <div className="seed-list" style={{ marginBottom: 8 }}>
        {seededReviews.map((s) => (
          <button key={s.frame_idx} className="seed-item" onClick={() => onSeek(s.frame_idx)}>
            <span className="mono">f{s.frame_idx}</span>
            <span style={{ color: '#E6E8EB' }}>{s.label}</span>
            <span style={{ color: '#9AA3AD' }}>{s.note}</span>
          </button>
        ))}
      </div>

      <div className="panel-section-title">Review Queue</div>
      <div style={{ fontSize: 11, color: '#9AA3AD', marginBottom: 4 }}>
        PII (face / license_plate) shown as amber/redaction targets. Vehicle/screen shown as scene context. Approve after verifying coverage.
      </div>

      {qaFrames.length === 0 ? (
        <div style={{ padding: 16, border: '1px solid #2A2F36', background: '#16191D', color: '#9AA3AD', fontSize: 12 }}>
          No QA-flagged frames loaded. Load the sample dataset to populate the queue.
        </div>
      ) : (
        <div className="qa-list">
          {qaFrames.slice(0, 300).map((f) => {
            const active = f.frame_idx === currentFrame;
            const isApproved = !!f.approved;
            const needs = f.detections.filter((d) => d.status === 'needs_qa' || d.status === 'manual_added').length;
            const piiCount = f.detections.filter((d) => isPii(d.class)).length;
            const ctxCount = f.detections.length - piiCount;
            return (
              <div key={f.frame_idx} className={`qa-item ${active ? 'active' : ''} ${isApproved ? 'approved' : ''}`} onClick={() => onSeek(f.frame_idx)}>
                <div className="qa-item-top">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span className="qa-frame">f{String(f.frame_idx).padStart(4,'0')} • {new Date(f.timestamp_sec * 1000).toISOString().slice(14, 19)}.{Math.floor((f.timestamp_sec % 1) * 10)}</span>
                  </div>
                  <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                    {f.flag_reasons.includes('motion_blur') && <span className="qa-badge amber">motion_blur</span>}
                    {isApproved ? <span className="qa-badge emerald">approved</span> : <span className="qa-badge amber">{needs} needs review</span>}
                  </div>
                </div>
                <div style={{ fontSize: 10, color: '#8B949E', fontFamily: 'var(--mono)' }}>PII {piiCount} · context {ctxCount}</div>

                {f.detections.length > 0 && (
                  <div className="qa-dets">
                    {f.detections.map((d) => (
                      <div key={d.id} className="qa-det-row" onClick={(e) => { e.stopPropagation(); onSeek(f.frame_idx); onSelectDetection(d.id); }}
                        style={{ background: selectedDetectionId === d.id ? '#1F2630' : 'transparent', padding: '2px 4px', borderRadius: 2 }}>
                        <span className="det-class" style={{ color: isPii(d.class) ? '#FCD34D' : '#93C5FD' }}>{d.class}</span>
                        <span style={{ fontSize: 9, color: '#8B949E' }}>{isPii(d.class) ? 'PII' : 'CTX'}</span>
                        <span>{(d.confidence * 100).toFixed(0)}%</span>
                        <span style={{ color: d.status === 'needs_qa' ? '#FCD34D' : d.status === 'approved' ? '#6EE7B7' : '#9AA3AD' }}>{d.status}</span>
                        <div style={{ display: 'flex', gap: 4, marginLeft: 'auto' }}>
                          <select
                            value={d.class}
                            onClick={(e) => e.stopPropagation()}
                            onChange={(e) => onUpdateDetection(f.frame_idx, d.id, { class: e.target.value as Detection['class'] })}
                            style={{ background: '#14171B', border: '1px solid #3A4048', color: '#D1D5DB', fontSize: 10, padding: '2px 4px', borderRadius: 2 }}
                            title="Edit class"
                          >
                            <option value="face">face</option>
                            <option value="license_plate">license_plate</option>
                            <option value="vehicle">vehicle</option>
                            <option value="screen">screen</option>
                          </select>
                          <button className="btn btn-small btn-icon" title="Delete box" onClick={(e) => { e.stopPropagation(); onDeleteDetection(f.frame_idx, d.id); }}><Trash2 size={12} /></button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                <div className="qa-actions">
                  {!isApproved ? (
                    <button className="btn btn-small btn-primary" onClick={(e) => { e.stopPropagation(); onApprove(f.frame_idx); }}><Check size={12} /> Approve Frame</button>
                  ) : (
                    <button className="btn btn-small" onClick={(e) => { e.stopPropagation(); onUnapprove(f.frame_idx); }}><X size={12} /> Unapprove</button>
                  )}
                  <button className="btn btn-small" onClick={(e) => { e.stopPropagation(); onSeek(f.frame_idx); }}><MapPin size={12} /> Go</button>
                </div>
              </div>
            );
          })}
          {qaFrames.length > 300 && <div style={{ fontSize: 11, color: '#9AA3AD', padding: 8 }}>Showing first 300 of {qaFrames.length} QA frames (export includes all).</div>}
        </div>
      )}
    </>
  );
}

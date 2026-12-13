import { useEffect, useState } from 'react';
import { Plus, Trash2, CornerDownLeft, CornerDownRight } from 'lucide-react';
import type { ActionSegment, ActionVerb, Hand } from '../types/schema';

interface Props {
  fps: number;
  currentFrame: number;
  actions: ActionSegment[];
  onActionsChange: (actions: ActionSegment[]) => void;
  onSeek: (frame: number) => void;
}

const VERBS: ActionVerb[] = ['pick', 'place', 'open', 'close', 'pour', 'wipe', 'inspect', 'other'];
const HANDS: Hand[] = ['left', 'right', 'both'];

function uid() {
  return `act_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

export default function ActionPanel({ fps, currentFrame, actions, onActionsChange, onSeek }: Props) {
  const [inFrame, setInFrame] = useState<number>(0);
  const [outFrame, setOutFrame] = useState<number>(0);
  const [verb, setVerb] = useState<ActionVerb>('pick');
  const [target, setTarget] = useState('');
  const [hand, setHand] = useState<Hand>('right');
  const [asrNote, setAsrNote] = useState('');
  const [asrLang, setAsrLang] = useState<'en-IN' | 'te-IN' | 'other'>('en-IN');

  useEffect(() => {
    const onIn = () => setInFrame(currentFrame);
    const onOut = () => setOutFrame(currentFrame);
    window.addEventListener('qa:set-in', onIn);
    window.addEventListener('qa:set-out', onOut);
    return () => {
      window.removeEventListener('qa:set-in', onIn);
      window.removeEventListener('qa:set-out', onOut);
    };
  }, [currentFrame]);

  const addAction = () => {
    const start = Math.min(inFrame, outFrame);
    const end = Math.max(inFrame, outFrame);
    const seg: ActionSegment = {
      id: uid(),
      start_frame: start,
      end_frame: end,
      start_sec: +(start / (fps || 30)).toFixed(3),
      end_sec: +(end / (fps || 30)).toFixed(3),
      verb,
      target_object: target.trim() || 'object',
      hand,
      asr_note: asrNote.trim(),
      asr_language: asrLang,
      qa_status: 'draft',
    };
    onActionsChange([...actions, seg].sort((a, b) => a.start_frame - b.start_frame));
    setAsrNote('');
  };

  const remove = (id: string) => onActionsChange(actions.filter((a) => a.id !== id));

  const update = (id: string, patch: Partial<ActionSegment>) => {
    onActionsChange(actions.map((a) => {
      if (a.id !== id) return a;
      const next = { ...a, ...patch };
      if (patch.start_frame !== undefined) next.start_sec = +(next.start_frame / (fps || 30)).toFixed(3);
      if (patch.end_frame !== undefined) next.end_sec = +(next.end_frame / (fps || 30)).toFixed(3);
      return next;
    }));
  };

  return (
    <>
      <div className="panel-section-title">Tag Action Interval</div>
      <div style={{ fontSize: 11, color: '#9AA3AD' }}>
        Use <span className="kbd">I</span> to set In-point and <span className="kbd">O</span> to set Out-point at the current frame.
      </div>

      <div className="form-grid">
        <div className="field-row">
          <div className="field">
            <label>In Frame (I)</label>
            <div style={{ display: 'flex', gap: 4 }}>
              <input className="mono" type="number" value={inFrame} onChange={(e) => setInFrame(Number(e.target.value))} />
              <button className="btn btn-small" onClick={() => setInFrame(currentFrame)} title="Set to current frame"><CornerDownLeft size={12} /></button>
            </div>
          </div>
          <div className="field">
            <label>Out Frame (O)</label>
            <div style={{ display: 'flex', gap: 4 }}>
              <input className="mono" type="number" value={outFrame} onChange={(e) => setOutFrame(Number(e.target.value))} />
              <button className="btn btn-small" onClick={() => setOutFrame(currentFrame)} title="Set to current frame"><CornerDownRight size={12} /></button>
            </div>
          </div>
        </div>

        <div className="field-row">
          <div className="field">
            <label>Verb</label>
            <select value={verb} onChange={(e) => setVerb(e.target.value as ActionVerb)}>
              {VERBS.map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </div>
          <div className="field">
            <label>Hand</label>
            <select value={hand} onChange={(e) => setHand(e.target.value as Hand)}>
              {HANDS.map((h) => <option key={h} value={h}>{h}</option>)}
            </select>
          </div>
        </div>

        <div className="field">
          <label>Target Object</label>
          <input type="text" value={target} onChange={(e) => setTarget(e.target.value)} placeholder="e.g. bottle, drawer, cloth" />
        </div>

        <div className="field-row">
          <div className="field">
            <label>ASR Language</label>
            <select value={asrLang} onChange={(e) => setAsrLang(e.target.value as 'en-IN' | 'te-IN' | 'other')}>
              <option value="en-IN">en-IN</option>
              <option value="te-IN">te-IN</option>
              <option value="other">other</option>
            </select>
          </div>
          <div className="field">
            <label>QA Status</label>
            <input value="draft (default)" disabled />
          </div>
        </div>

        <div className="field">
          <label>Speech / ASR Note ({asrLang})</label>
          <textarea value={asrNote} onChange={(e) => setAsrNote(e.target.value)} placeholder="Optional transcript / note for this action..." />
        </div>

        <button className="btn btn-primary" onClick={addAction}>
          <Plus size={14} /> Add Action Segment
        </button>
      </div>

      <div className="panel-section-title" style={{ marginTop: 10 }}>Tagged Actions</div>
      {actions.length === 0 ? (
        <div style={{ padding: 12, border: '1px solid #2A2F36', background: '#16191D', color: '#9AA3AD', fontSize: 12 }}>
          No actions tagged yet.
        </div>
      ) : (
        <div className="segment-list">
          {actions.map((a) => (
            <div key={a.id} className="segment-item">
              <div className="segment-top">
                <div>
                  <div className="segment-name">{a.verb} <span style={{ color: '#9AA3AD' }}>{a.target_object}</span></div>
                  <div className="segment-meta">[{a.start_frame}–{a.end_frame}] {a.start_sec.toFixed(2)}s–{a.end_sec.toFixed(2)}s · {a.hand} · {a.asr_language}</div>
                </div>
                <div style={{ display: 'flex', gap: 4 }}>
                  <button className="btn btn-small" onClick={() => onSeek(a.start_frame)}>Go</button>
                  <button className="btn btn-small btn-danger btn-icon" onClick={() => remove(a.id)} title="Delete"><Trash2 size={12} /></button>
                </div>
              </div>
              {a.asr_note && <div className="segment-note">"{a.asr_note}"</div>}
              <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                <label style={{ fontSize: 10, color: '#9AA3AD' }}>Status</label>
                <select
                  value={a.qa_status}
                  onChange={(e) => update(a.id, { qa_status: e.target.value as ActionSegment['qa_status'] })}
                  style={{ background: '#14171B', border: '1px solid #3A4048', color: '#D1D5DB', fontSize: 10, padding: '2px 4px', borderRadius: 2 }}
                >
                  <option value="draft">draft</option>
                  <option value="approved">approved</option>
                  <option value="flagged">flagged</option>
                </select>
              </div>
            </div>
          ))}
        </div>
      )}
    </>
  );
}

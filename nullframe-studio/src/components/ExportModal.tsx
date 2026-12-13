import { X, Download, AlertTriangle, CheckCircle2 } from 'lucide-react';
import type { QaIssue } from '../types/schema';

interface Props {
  issues: QaIssue[];
  actionsCount: number;
  frameCount: number;
  onClose: () => void;
  onExportQa: () => void;
  onExportCoco: () => void;
  onExportActions: () => void;
}

export default function ExportModal({ issues, actionsCount, frameCount, onClose, onExportQa, onExportCoco, onExportActions }: Props) {
  const errors = issues.filter((i) => i.level === 'error');
  const warnings = issues.filter((i) => i.level === 'warning');

  return (
    <div className="modal-backdrop" onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="modal">
        <div className="modal-header">
          <div>
            <h2 className="modal-title">Export QA Package</h2>
            <p className="modal-sub">Pre-export validation checks. You can still export with warnings/errors, but resolve errors for clean handoff.</p>
          </div>
          <button className="btn btn-icon" onClick={onClose} aria-label="Close"><X size={16} /></button>
        </div>

        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <span className="meta-pill">FLAGGED FRAMES <span className="mono">{frameCount}</span></span>
          <span className="meta-pill">ACTIONS <span className="mono">{actionsCount}</span></span>
          <span className="meta-pill" style={{ borderColor: errors.length ? '#7A2E2E' : '#2A2F36', color: errors.length ? '#FCA5A5' : '#9AA3AD' }}>ERRORS <span className="mono">{errors.length}</span></span>
          <span className="meta-pill" style={{ borderColor: warnings.length ? '#5C4512' : '#2A2F36', color: warnings.length ? '#FCD34D' : '#9AA3AD' }}>WARNINGS <span className="mono">{warnings.length}</span></span>
        </div>

        <div>
          <div className="panel-section-title" style={{ marginBottom: 8 }}>Validation</div>
          <div className="issue-list">
            {issues.length === 0 ? (
              <div className="issue ok">
                <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                  <CheckCircle2 size={14} /> All checks passed. No unapproved PII frames, no overlaps, no ultra-short clips.
                </div>
              </div>
            ) : (
              issues.map((issue, idx) => (
                <div key={idx} className={`issue ${issue.level}`}>
                  <div style={{ display: 'flex', gap: 8, alignItems: 'flex-start' }}>
                    <AlertTriangle size={14} style={{ marginTop: 1, flexShrink: 0 }} />
                    <span>{issue.message}</span>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        <div>
          <div className="panel-section-title" style={{ marginBottom: 8 }}>Downloads</div>
          <div className="export-actions">
            <button className="btn btn-primary" onClick={onExportQa}>
              <Download size={14} /> qa_verified_redactions.json
            </button>
            <button className="btn" onClick={onExportCoco}>
              <Download size={14} /> coco_pii_annotations.json
            </button>
            <button className="btn" onClick={onExportActions}>
              <Download size={14} /> robotics_actions.jsonl
            </button>
          </div>
          <p style={{ margin: '10px 0 0 0', fontSize: 11, color: '#9AA3AD' }}>
            Exports run locally in the browser. No data is uploaded.
          </p>
        </div>
      </div>
    </div>
  );
}

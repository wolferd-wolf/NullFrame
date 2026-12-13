import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Download, FileJson, Film, FolderOpen, Play, Pause, SkipBack, SkipForward, ShieldCheck, Eye, EyeOff, X } from 'lucide-react';
import type { ActionSegment, Detection, FrameRecord, QaIssue, QaReview } from './types/schema';
import VideoCanvas, { type VideoCanvasHandle } from './components/VideoCanvas';
import TimelineBar from './components/TimelineBar';
import QaQueuePanel from './components/QaQueuePanel';
import ActionPanel from './components/ActionPanel';
import ExportModal from './components/ExportModal';

function clamp(n: number, min: number, max: number) { return Math.max(min, Math.min(max, n)); }
function uid(prefix: string) { return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`; }

interface MetricsLog {
  resolution?: string;
  fps_video?: number;
  frames_total?: number;
  frames_processed?: number;
  elapsed_sec?: number;
  processing_fps?: number;
  peak_rss_mb?: number;
  summary?: { total_detections?: number; auto_redacted?: number; needs_qa?: number; frames_needing_qa?: number };
  detections_by_class?: { face?: number; license_plate?: number; vehicle?: number; screen?: number };
  model_notes?: Record<string, string>;
  high_sharpness_zero_license_plate_frames_count?: number;
  high_sharpness_zero_license_plate_frames_first_50?: Array<{ frame_idx: number; sharpness: number; vehicle_dets: number; total_dets: number }>;
}

interface ReviewSeed {
  frame_idx: number;
  label: string;
  note: string;
}


const SEEDED_ACTIONS: ActionSegment[] = [
  { id: 'act_seed_01', start_frame: 15,  end_frame: 120, start_sec: 0.5,  end_sec: 4.0,  verb: 'inspect', target_object: 'approaching_traffic',    hand: 'both',  asr_note: 'Dense oncoming traffic; multiple vehicle plates visible.', asr_language: 'en-IN', qa_status: 'draft' },
  { id: 'act_seed_02', start_frame: 150, end_frame: 240, start_sec: 5.0,  end_sec: 8.0,  verb: 'inspect', target_object: 'two_wheeler_pass',       hand: 'both',  asr_note: 'Two-wheelers passing close; plate/face redaction check.',   asr_language: 'en-IN', qa_status: 'draft' },
  { id: 'act_seed_03', start_frame: 300, end_frame: 390, start_sec: 10.0, end_sec: 13.0, verb: 'inspect', target_object: 'approaching_car_plate',  hand: 'both',  asr_note: 'Approaching car with front plate in clear view.',           asr_language: 'en-IN', qa_status: 'draft' },
  { id: 'act_seed_04', start_frame: 430, end_frame: 500, start_sec: 14.33,end_sec: 16.67,verb: 'inspect', target_object: 'mixed_traffic_lane',     hand: 'both',  asr_note: 'Mixed traffic; sharpness spike frames need plate QA.',       asr_language: 'en-IN', qa_status: 'draft' },
  { id: 'act_seed_05', start_frame: 560, end_frame: 660, start_sec: 18.67,end_sec: 22.0, verb: 'inspect', target_object: 'pedestrian_crossing',    hand: 'both',  asr_note: 'Pedestrian/rider crossing zone; verify face blur coverage.', asr_language: 'en-IN', qa_status: 'draft' },
  { id: 'act_seed_06', start_frame: 690, end_frame: 740, start_sec: 23.0, end_sec: 24.67,verb: 'inspect', target_object: 'late_frame_plate_check', hand: 'both',  asr_note: 'Late-segment vehicles; confirm no missed plates.',            asr_language: 'en-IN', qa_status: 'draft' },
];
const SEEDED_REVIEWS: ReviewSeed[] = [
  { frame_idx: 0, label: 'Scene start', note: 'Opening frame: verify initial vehicle/plate coverage on approach.' },
  { frame_idx: 187, label: 'Dense two-wheeler pass', note: 'High-density traffic; confirm multiple two-wheeler plates/faces blurred.' },
  { frame_idx: 374, label: 'Approaching car plate', note: 'Oncoming/near-field plate readability check before/after redaction.' },
  { frame_idx: 436, label: 'Sharp frame / plate miss risk', note: 'High sharpness (Laplacian > 250) with zero license_plate detection — manual review target.' },
  { frame_idx: 562, label: 'Mixed traffic context', note: 'Vehicles + riders in frame; verify PII vs scene-context boxes.' },
  { frame_idx: 721, label: 'Pedestrian / rider crossing', note: 'Crossing moment; verify face/plate handling under motion.' },
];

interface AuditFrame { frame: number; src: string; label: string; }
const DEFAULT_AUDIT_FRAMES: AuditFrame[] = [];

function normalizeQaReview(raw: QaReview): QaReview {
  const frames = (raw.frames || []).map((f) => ({
    ...f,
    flag_reasons: f.flag_reasons || [],
    approved: f.approved ?? false,
    detections: (f.detections || []).map((d) => ({ ...d, source: (d.source ?? 'model') as 'model' | 'manual' })),
  }));
  return { ...raw, frames };
}

function emptyReview(): QaReview {
  return {
    schema_version: '1.0',
    video_metadata: { source_video: '', width: 0, height: 0, fps: 30, frame_count: 0, duration_sec: 0 },
    frames: [],
  };
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasHandleRef = useRef<VideoCanvasHandle | null>(null);

  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [rawVideoUrl, setRawVideoUrl] = useState<string | null>(null);
  const [redactedVideoUrl, setRedactedVideoUrl] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<'raw' | 'redacted'>('redacted');
  const [videoName, setVideoName] = useState<string>('No video loaded');
  const [review, setReview] = useState<QaReview>(emptyReview());
  const [metrics, setMetrics] = useState<MetricsLog | null>(null);
  const [actions, setActions] = useState<ActionSegment[]>([]);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [activeTab, setActiveTab] = useState<'qa' | 'actions' | 'metrics'>('qa');
  const [showExport, setShowExport] = useState(false);
  const [selectedDetectionId, setSelectedDetectionId] = useState<string | null>(null);
  const [drawMode, setDrawMode] = useState(true);
  const [statusMsg, setStatusMsg] = useState<string>('Load the sample dataset to review the real Indian road benchmark (raw + Stage 1 redacted).');
  const [zoomSrc, setZoomSrc] = useState<string | null>(null);
  const [showContext, setShowContext] = useState(true);
  const [auditFrames, setAuditFrames] = useState<AuditFrame[]>(DEFAULT_AUDIT_FRAMES);
  const [showAudit, setShowAudit] = useState(false);

  const fps = review.video_metadata.fps || 30;
  const totalFrames = review.video_metadata.frame_count || Math.max(0, Math.floor(duration * fps));

  const frameMap = useMemo(() => {
    const m = new Map<number, FrameRecord>();
    for (const f of review.frames) m.set(f.frame_idx, f);
    return m;
  }, [review.frames]);

  const currentFrameRecord = frameMap.get(currentFrame);

  const qaFrames = useMemo(() => {
    return review.frames
      .filter((f) => f.needs_qa || f.detections.some((d) => d.status === 'needs_qa') || f.flag_reasons.length > 0)
      .sort((a, b) => a.frame_idx - b.frame_idx);
  }, [review.frames]);

  const needsQaCount = useMemo(() => review.frames.filter((f) => f.needs_qa && !f.approved).length, [review.frames]);
  const approvedCount = useMemo(() => review.frames.filter((f) => f.approved).length, [review.frames]);

  const syncFrameFromVideo = useCallback(() => {
    const v = videoRef.current;
    if (!v) return;
    const t = v.currentTime;
    setCurrentTime(t);
    setCurrentFrame(clamp(Math.round(t * fps), 0, Math.max(0, totalFrames - 1)));
  }, [fps, totalFrames]);

  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    const onTime = () => syncFrameFromVideo();
    const onPlay = () => setPlaying(true);
    const onPause = () => { setPlaying(false); syncFrameFromVideo(); };
    const onLoaded = () => {
      setDuration(v.duration || 0);
      setReview((prev) => {
        if (prev.video_metadata.frame_count > 0) return prev;
        const inferredFrames = Math.round((v.duration || 0) * (prev.video_metadata.fps || 30));
        return {
          ...prev,
          video_metadata: {
            ...prev.video_metadata,
            frame_count: inferredFrames,
            duration_sec: v.duration || 0,
            width: prev.video_metadata.width || v.videoWidth,
            height: prev.video_metadata.height || v.videoHeight,
          },
        };
      });
      syncFrameFromVideo();
    };
    v.addEventListener('timeupdate', onTime);
    v.addEventListener('play', onPlay);
    v.addEventListener('pause', onPause);
    v.addEventListener('loadedmetadata', onLoaded);
    v.addEventListener('seeked', onTime);
    return () => {
      v.removeEventListener('timeupdate', onTime);
      v.removeEventListener('play', onPlay);
      v.removeEventListener('pause', onPause);
      v.removeEventListener('loadedmetadata', onLoaded);
      v.removeEventListener('seeked', onTime);
    };
  }, [syncFrameFromVideo, videoUrl]);

  const seekToFrame = useCallback((frame: number) => {
    const v = videoRef.current;
    if (!v) return;
    const f = clamp(frame, 0, Math.max(0, totalFrames - 1));
    const t = f / fps;
    v.currentTime = t;
    setCurrentFrame(f);
    setCurrentTime(t);
  }, [fps, totalFrames]);

  const stepFrame = useCallback((delta: number) => {
    const v = videoRef.current;
    if (v && !v.paused) v.pause();
    seekToFrame(currentFrame + delta);
  }, [currentFrame, seekToFrame]);

  const togglePlay = useCallback(() => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) void v.play(); else v.pause();
  }, []);

  const goToQaFrame = useCallback((dir: 1 | -1) => {
    if (qaFrames.length === 0) { setStatusMsg('No QA-flagged frames in the loaded review.'); return; }
    const sorted = qaFrames.map((f) => f.frame_idx);
    if (dir === 1) seekToFrame(sorted.find((f) => f > currentFrame) ?? sorted[0]);
    else seekToFrame([...sorted].reverse().find((f) => f < currentFrame) ?? sorted[sorted.length - 1]);
  }, [qaFrames, currentFrame, seekToFrame]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || (e.target as HTMLElement | null)?.isContentEditable) return;
      if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
      else if (e.code === 'ArrowLeft') { e.preventDefault(); stepFrame(e.shiftKey ? -10 : -1); }
      else if (e.code === 'ArrowRight') { e.preventDefault(); stepFrame(e.shiftKey ? 10 : 1); }
      else if (e.key === 'n' || e.key === 'N') { e.preventDefault(); goToQaFrame(1); }
      else if (e.key === 'p' || e.key === 'P') { e.preventDefault(); goToQaFrame(-1); }
      else if (e.key === 'i' || e.key === 'I') { e.preventDefault(); window.dispatchEvent(new CustomEvent('qa:set-in')); setActiveTab('actions'); }
      else if (e.key === 'o' || e.key === 'O') { e.preventDefault(); window.dispatchEvent(new CustomEvent('qa:set-out')); setActiveTab('actions'); }
      else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); handleToggleView(); }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [togglePlay, stepFrame, goToQaFrame]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleToggleView = useCallback(() => {
    setViewMode((prev) => {
      const next = prev === 'raw' ? 'redacted' : 'raw';
      const targetUrl = next === 'raw' ? rawVideoUrl : redactedVideoUrl;
      if (targetUrl) {
        const v = videoRef.current;
        const t = v?.currentTime ?? currentTime;
        const wasPlaying = v ? !v.paused : false;
        setVideoUrl(targetUrl);
        // seek after source swap
        setTimeout(() => {
          const v2 = videoRef.current;
          if (v2) {
            v2.currentTime = t;
            if (wasPlaying) void v2.play();
          }
        }, 60);
        setVideoName(next === 'raw' ? 'india_dashcam_day_25s (raw unblurred)' : 'india_dashcam_day_25s (Stage 1 redacted)');
        setStatusMsg(next === 'raw' ? 'Viewing RAW unblurred source.' : 'Viewing Stage 1 redacted output.');
      } else {
        setStatusMsg('Load the sample dataset to enable Raw/Redacted toggle.');
      }
      return next;
    });
  }, [rawVideoUrl, redactedVideoUrl, currentTime]);

  // When videoUrl changes due to toggle, preserve seek on loadedmetadata
  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    const onLoaded = () => {
      // keep currentTime in sync with state
      if (Math.abs(v.currentTime - currentTime) > 0.5) v.currentTime = currentTime;
    };
    v.addEventListener('loadedmetadata', onLoaded);
    return () => v.removeEventListener('loadedmetadata', onLoaded);
  }, [videoUrl, currentTime]);

  const updateFrameRecord = useCallback((frameIdx: number, updater: (f: FrameRecord) => FrameRecord) => {
    setReview((prev) => {
      const idx = prev.frames.findIndex((f) => f.frame_idx === frameIdx);
      if (idx === -1) {
        const created: FrameRecord = updater({ frame_idx: frameIdx, timestamp_sec: frameIdx / (prev.video_metadata.fps || 30), needs_qa: false, flag_reasons: [], detections: [], approved: false });
        return { ...prev, frames: [...prev.frames, created].sort((a, b) => a.frame_idx - b.frame_idx) };
      }
      const next = [...prev.frames];
      next[idx] = updater(next[idx]);
      return { ...prev, frames: next };
    });
  }, []);

  const handleAddDetection = useCallback((bbox: [number, number, number, number]) => {
    const det: Detection = { id: uid(`manual_f${currentFrame}`), class: 'license_plate', confidence: 1, status: 'manual_added', bbox_xyxy: bbox, source: 'manual' };
    updateFrameRecord(currentFrame, (f) => ({ ...f, needs_qa: true, detections: [...f.detections, det] }));
    setSelectedDetectionId(det.id);
    setStatusMsg(`Added manual redaction box at frame ${currentFrame}.`);
  }, [currentFrame, updateFrameRecord]);

  const handleUpdateDetection = useCallback((frameIdx: number, detId: string, patch: Partial<Detection>) => {
    updateFrameRecord(frameIdx, (f) => ({ ...f, detections: f.detections.map((d) => d.id === detId ? { ...d, ...patch } : d) }));
  }, [updateFrameRecord]);

  const handleDeleteDetection = useCallback((frameIdx: number, detId: string) => {
    updateFrameRecord(frameIdx, (f) => {
      const detections = f.detections.filter((d) => d.id !== detId);
      const needs_qa = detections.some((d) => d.status === 'needs_qa' || d.status === 'manual_added') || f.flag_reasons.length > 0;
      return { ...f, detections, needs_qa };
    });
    if (selectedDetectionId === detId) setSelectedDetectionId(null);
  }, [updateFrameRecord, selectedDetectionId]);

  const handleApproveFrame = useCallback((frameIdx: number) => {
    updateFrameRecord(frameIdx, (f) => ({ ...f, approved: true, needs_qa: false, detections: f.detections.map((d) => (d.status === 'needs_qa' || d.status === 'manual_added') ? { ...d, status: 'approved' as const } : d) }));
    setStatusMsg(`Frame ${frameIdx} approved.`);
  }, [updateFrameRecord]);

  const handleUnapproveFrame = useCallback((frameIdx: number) => {
    updateFrameRecord(frameIdx, (f) => ({ ...f, approved: false, needs_qa: f.detections.some((d) => d.status !== 'auto_redacted' && d.status !== 'approved') || f.flag_reasons.length > 0 || f.detections.some((d) => d.source === 'manual') }));
  }, [updateFrameRecord]);

  const loadReviewObject = useCallback((data: QaReview, name: string) => {
    const normalized = normalizeQaReview(data);
    setReview(normalized);
    setCurrentFrame(0);
    setCurrentTime(0);
    setActions([]);
    setSelectedDetectionId(null);
    setStatusMsg(`Loaded QA review: ${name} (${normalized.frames.length} frame records).`);
  }, []);

  const handleLoadSample = useCallback(async () => {
    try {
      setStatusMsg('Loading NullFrame India road benchmark dataset...');
      const [qaRes, metricsRes, auditRes] = await Promise.all([
        fetch('/sample/qa_review.json'),
        fetch('/sample/metrics_log.json'),
        fetch('/sample/qa_frames/manifest.json'),
      ]);
      if (!qaRes.ok) throw new Error(`qa_review.json fetch failed: ${qaRes.status}`);
      const data = (await qaRes.json()) as QaReview;
      if (metricsRes.ok) setMetrics((await metricsRes.json()) as MetricsLog);
      if (auditRes.ok) setAuditFrames((await auditRes.json()) as AuditFrame[]);
      setRawVideoUrl('/sample/india_dashcam_day_25s_raw.mp4');
      setRedactedVideoUrl('/sample/india_dashcam_day_25s_redacted.mp4');
      setViewMode('redacted');
      setVideoName('india_dashcam_day_25s (redacted)');
      setVideoUrl('/sample/india_dashcam_day_25s_redacted.mp4');
      loadReviewObject(data, 'sample/qa_review.json');
      setActions(SEEDED_ACTIONS);
    } catch (err) {
      setStatusMsg(`Failed to load sample: ${String(err)}`);
    }
  }, [loadReviewObject]);

  const handleVideoFile = useCallback((file: File) => {
    const url = URL.createObjectURL(file);
    setVideoUrl(url); setRawVideoUrl(null); setRedactedVideoUrl(url); setViewMode('redacted');
    setVideoName(file.name);
    setStatusMsg(`Loaded video: ${file.name}`);
  }, []);

  const handleJsonFile = useCallback(async (file: File) => {
    try { const data = JSON.parse(await file.text()) as QaReview; loadReviewObject(data, file.name); }
    catch (err) { setStatusMsg(`Failed to parse JSON: ${String(err)}`); }
  }, [loadReviewObject]);

  const qaIssues = useMemo<QaIssue[]>(() => {
    const issues: QaIssue[] = [];
    for (const f of review.frames) {
      const hasNeedsQa = f.detections.some((d) => d.status === 'needs_qa' || d.status === 'manual_added');
      if ((f.needs_qa || hasNeedsQa) && !f.approved) issues.push({ level: 'error', message: `Frame ${f.frame_idx} (${f.timestamp_sec.toFixed(2)}s) has unapproved PII/QA items.`, frame_idx: f.frame_idx });
      if (f.flag_reasons.includes('motion_blur')) issues.push({ level: 'warning', message: `Frame ${f.frame_idx} flagged for motion blur — verify redaction coverage.`, frame_idx: f.frame_idx });
      for (const d of f.detections) if (d.source === 'manual' && d.status !== 'approved') issues.push({ level: 'error', message: `Manual box ${d.id} on frame ${f.frame_idx} is not approved.`, frame_idx: f.frame_idx });
    }
    const sorted = [...actions].sort((a, b) => a.start_frame - b.start_frame || a.end_frame - b.end_frame);
    for (let i = 0; i < sorted.length; i++) for (let j = i + 1; j < sorted.length; j++) {
      const a = sorted[i], b = sorted[j];
      if (b.start_frame <= a.end_frame && a.start_frame <= b.end_frame) issues.push({ level: 'error', message: `Action overlap: ${a.id} [${a.start_frame}-${a.end_frame}] overlaps ${b.id} [${b.start_frame}-${b.end_frame}].`, segment_id: a.id });
    }
    for (const a of actions) {
      const len = a.end_frame - a.start_frame;
      if (len < 6) issues.push({ level: 'warning', message: `Action ${a.id} is ultra-short (${len} frames).`, segment_id: a.id });
      if (a.start_frame > a.end_frame) issues.push({ level: 'error', message: `Action ${a.id} has start_frame > end_frame.`, segment_id: a.id });
    }
    return issues;
  }, [review.frames, actions]);

  const downloadBlob = (name: string, content: string, type: string) => {
    const blob = new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a'); a.href = url; a.download = name; a.click(); URL.revokeObjectURL(url);
  };
  const exportQaVerified = () => downloadBlob('qa_verified_redactions.json', JSON.stringify({ schema_version: '1.0', exported_at: new Date().toISOString(), source_video: videoName, video_metadata: review.video_metadata, summary: { total_flagged_frames: review.frames.length, approved_frames: review.frames.filter((f) => f.approved).length, unapproved_frames: review.frames.filter((f) => !f.approved).length, total_detections: review.frames.reduce((n, f) => n + f.detections.length, 0), manual_detections: review.frames.reduce((n, f) => n + f.detections.filter((d) => d.source === 'manual').length, 0) }, frames: review.frames }, null, 2), 'application/json');
  const exportCoco = () => {
    const categories = [{ id: 1, name: 'face' }, { id: 2, name: 'screen' }, { id: 3, name: 'vehicle' }, { id: 4, name: 'license_plate' }];
    const catMap: Record<string, number> = { face: 1, screen: 2, vehicle: 3, license_plate: 4 };
    const images: Array<Record<string, unknown>> = []; const annotations: Array<Record<string, unknown>> = []; const seen = new Set<number>(); let annId = 1;
    for (const f of review.frames) {
      if (!seen.has(f.frame_idx)) { seen.add(f.frame_idx); images.push({ id: f.frame_idx + 1, file_name: `${videoName}#frame=${f.frame_idx}`, width: review.video_metadata.width, height: review.video_metadata.height, frame_idx: f.frame_idx, timestamp_sec: f.timestamp_sec }); }
      for (const d of f.detections) { const [x1, y1, x2, y2] = d.bbox_xyxy; const w = Math.max(0, x2 - x1); const h = Math.max(0, y2 - y1); annotations.push({ id: annId++, image_id: f.frame_idx + 1, category_id: catMap[d.class] || 0, bbox: [x1, y1, w, h], area: w * h, iscrowd: 0, attributes: { confidence: d.confidence, status: d.status, source: d.source || 'model', frame_idx: f.frame_idx } }); }
    }
    downloadBlob('coco_pii_annotations.json', JSON.stringify({ info: { description: 'NullFrame PII export' }, categories, images, annotations }, null, 2), 'application/json');
  };
  const exportActionsJsonl = () => downloadBlob('robotics_actions.jsonl', actions.map((a) => JSON.stringify({ ...a, source_video: videoName, fps })).join('\n') + (actions.length ? '\n' : ''), 'application/x-ndjson');

  const currentDetectionsAll = currentFrameRecord?.detections ?? [];
  const currentDetections = useMemo(() => showContext ? currentDetectionsAll : currentDetectionsAll.filter((d) => d.class === 'face' || d.class === 'license_plate'), [currentDetectionsAll, showContext]);

  const detCounts = useMemo(() => {
    let face = 0, plate = 0, vehicle = 0, screen = 0;
    for (const f of review.frames) for (const d of f.detections) {
      if (d.class === 'face') face++; else if (d.class === 'license_plate') plate++; else if (d.class === 'vehicle') vehicle++; else if (d.class === 'screen') screen++;
    }
    return { face, plate, vehicle, screen, total: face + plate + vehicle + screen };
  }, [review.frames]);

  return (
    <div className="app">
      <header className="header">
        <div className="header-left">
          <div className="brand">
            <span className="brand-name">NULLFRAME STUDIO</span>
            <span className="brand-sub">Stage 1 PII Redaction + Stage 2 Review</span>
          </div>
        </div>
        <div className="header-right">
          <button className="btn btn-primary" onClick={() => void handleLoadSample()}><FolderOpen size={14} /> Load Sample Dataset</button>
          <label className="btn file-input-label"><Film size={14} /> Open MP4<input type="file" accept="video/mp4,video/*" onChange={(e) => { const f = e.target.files?.[0]; if (f) handleVideoFile(f); e.target.value = ''; }} /></label>
          <label className="btn file-input-label"><FileJson size={14} /> Open review JSON<input type="file" accept="application/json,.json" onChange={(e) => { const f = e.target.files?.[0]; if (f) void handleJsonFile(f); e.target.value = ''; }} /></label>
          <button className="btn btn-amber" onClick={() => setShowExport(true)}><Download size={14} /> Export</button>
        </div>
      </header>

      <div className="main">
        <div className="workspace">
          <div className="video-area">
            <div className="video-toolbar">
              <div className="video-toolbar-left">
                <span className="meta-pill">{videoName}</span>
                <span className="meta-pill">FRAME <span className="mono">{currentFrame}</span> / <span className="mono">{Math.max(0, totalFrames - 1)}</span></span>
                <span className="meta-pill">FPS <span className="mono">{fps.toFixed(2)}</span></span>
                <span className="meta-pill amber">NEEDS REVIEW <span className="mono">{needsQaCount}</span></span>
                <span className="meta-pill emerald">APPROVED <span className="mono">{approvedCount}</span></span>
              </div>
              <div className="video-toolbar-right">
                <div className="view-toggle" title="Toggle Raw / Stage 1 Redacted (R)">
                  <button className={`btn btn-small ${viewMode === 'raw' ? 'btn-primary' : ''}`} onClick={() => { if (viewMode !== 'raw') handleToggleView(); }}>Raw Unblurred</button>
                  <button className={`btn btn-small ${viewMode === 'redacted' ? 'btn-primary' : ''}`} onClick={() => { if (viewMode !== 'redacted') handleToggleView(); }}>Stage 1 Redacted</button>
                </div>
                <button className="btn btn-small" onClick={() => stepFrame(-1)} title="Prev frame (Left Arrow)"><SkipBack size={13} /> -1f</button>
                <button className="btn btn-small" onClick={togglePlay} title="Play/Pause (Space)">{playing ? <Pause size={13} /> : <Play size={13} />} {playing ? 'Pause' : 'Play'}</button>
                <button className="btn btn-small" onClick={() => stepFrame(1)} title="Next frame (Right Arrow)">+1f <SkipForward size={13} /></button>
                <button className="btn btn-small" onClick={() => goToQaFrame(-1)} title="Prev QA frame (P)">P Prev QA</button>
                <button className="btn btn-small" onClick={() => goToQaFrame(1)} title="Next QA frame (N)">N Next QA</button>

                <button className={`btn btn-small ${showContext ? 'btn-primary' : ''}`} onClick={() => setShowContext((v) => !v)} title="Show vehicle/scene context boxes">{showContext ? <Eye size={13} /> : <EyeOff size={13} />} Context {showContext ? 'ON' : 'OFF'}</button>
                <button className={`btn btn-small ${drawMode ? 'btn-primary' : ''}`} onClick={() => setDrawMode((v) => !v)}>Draw Box {drawMode ? 'ON' : 'OFF'}</button>
              </div>
            </div>

            <div className="canvas-wrap">
              {videoUrl ? (
                <VideoCanvas
                  ref={canvasHandleRef}
                  videoRef={videoRef}
                  videoUrl={videoUrl}
                  detections={currentDetections}
                  selectedDetectionId={selectedDetectionId}
                  drawMode={drawMode}
                  onSelectDetection={setSelectedDetectionId}
                  onAddDetection={handleAddDetection}
                  onDeleteDetection={(id) => handleDeleteDetection(currentFrame, id)}
                />
              ) : (
                <div className="empty-state">
                  <h3>No dataset loaded</h3>
                  <p>Click <strong>Load Sample Dataset</strong> to open the real Indian road benchmark (raw unblurred + Stage 1 redacted) with QA review data.</p>
                  <p style={{ marginTop: 10, fontSize: 11, color: '#7B8794' }}>
                    Shortcuts: <span className="kbd">Space</span> play/pause <span className="kbd">←</span>/<span className="kbd">→</span> step <span className="kbd">N</span>/<span className="kbd">P</span> next/prev QA <span className="kbd">R</span> raw/redacted toggle <span className="kbd">I</span>/<span className="kbd">O</span> action in/out
                  </p>
                </div>
              )}
            </div>

            <div className="help-row">
              <span><span className="kbd">Space</span> Play/Pause</span>
              <span><span className="kbd">←</span><span className="kbd">→</span> Step frame</span>
              <span><span className="kbd">N</span>/<span className="kbd">P</span> Next/Prev QA</span>
              <span><span className="kbd">R</span> Raw/Redacted</span>
              <span><span className="kbd">I</span>/<span className="kbd">O</span> Action In/Out</span>

              <span style={{ marginLeft: 'auto', color: '#7B8794' }}>{statusMsg}</span>
            </div>
          </div>

          <TimelineBar
            fps={fps}
            totalFrames={totalFrames}
            currentFrame={currentFrame}
            duration={duration}
            qaFrames={review.frames}
            actions={actions}
            onSeek={seekToFrame}
          />

          {/* Before/After Frame Audit Strip */}
          <div className="audit-strip-wrap">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, marginBottom: showAudit ? 8 : 0 }}>
              <div className="panel-section-title" style={{ margin: 0 }}>Before vs. After Frame Audit</div>
              <button className="btn btn-small" onClick={() => setShowAudit((v) => !v)}>{showAudit ? 'Hide' : 'Show'} ({auditFrames.length})</button>
            </div>
            {showAudit && (
              <div className="audit-strip">
                {auditFrames.map((a) => (
                  <button key={a.frame} className="audit-card" onClick={() => setZoomSrc(a.src)} title={`Open ${a.label}`}>
                    <img src={a.src} alt={a.label} loading="lazy" />
                    <span className="audit-label">{a.label}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        <aside className="right-panel">
          <div className="panel-tabs">
            <button className={`panel-tab ${activeTab === 'qa' ? 'active' : ''}`} onClick={() => setActiveTab('qa')}>PII Review Queue ({qaFrames.length})</button>
            <button className={`panel-tab ${activeTab === 'actions' ? 'active' : ''}`} onClick={() => setActiveTab('actions')}>Actions ({actions.length})</button>
            <button className={`panel-tab ${activeTab === 'metrics' ? 'active' : ''}`} onClick={() => setActiveTab('metrics')}>Run Metrics</button>
          </div>
          <div className="panel-body">
            {activeTab === 'qa' ? (
              <QaQueuePanel
                frames={review.frames}
                currentFrame={currentFrame}
                selectedDetectionId={selectedDetectionId}
                onSeek={seekToFrame}
                onSelectDetection={setSelectedDetectionId}
                onApprove={handleApproveFrame}
                onUnapprove={handleUnapproveFrame}
                onDeleteDetection={handleDeleteDetection}
                onUpdateDetection={handleUpdateDetection}
                seededReviews={SEEDED_REVIEWS}
              />
            ) : activeTab === 'actions' ? (
              <ActionPanel fps={fps} currentFrame={currentFrame} actions={actions} onActionsChange={setActions} onSeek={seekToFrame} />
            ) : (
              <div className="metrics-panel">
                <div className="panel-section-title">Stage 1 Telemetry (actual run)</div>
                <div className="metrics-grid">
                  <div className="metric"><span className="metric-label">Source</span><span className="metric-value">India dashcam (1440x1080, 30fps)</span></div>
                  <div className="metric"><span className="metric-label">Frames processed</span><span className="metric-value mono">{metrics?.frames_processed ?? totalFrames} / {metrics?.frames_total ?? totalFrames}</span></div>
                  <div className="metric"><span className="metric-label">CPU processing FPS</span><span className="metric-value mono">{metrics?.processing_fps?.toFixed(2) ?? '—'}</span></div>
                  <div className="metric"><span className="metric-label">Peak RAM</span><span className="metric-value mono">{metrics?.peak_rss_mb ? `${metrics.peak_rss_mb.toFixed(1)} MB` : '—'}</span></div>
                  <div className="metric"><span className="metric-label">Total detections</span><span className="metric-value mono">{metrics?.summary?.total_detections ?? detCounts.total}</span></div>
                  <div className="metric"><span className="metric-label">Auto-redacted</span><span className="metric-value mono">{metrics?.summary?.auto_redacted ?? '—'}</span></div>
                  <div className="metric"><span className="metric-label">Needs Review</span><span className="metric-value mono">{metrics?.summary?.needs_qa ?? '—'}</span></div>
                  <div className="metric"><span className="metric-label">Faces redacted (det.)</span><span className="metric-value mono">{metrics?.detections_by_class?.face ?? detCounts.face}</span></div>
                  <div className="metric"><span className="metric-label">License plates redacted</span><span className="metric-value mono">{metrics?.detections_by_class?.license_plate ?? detCounts.plate}</span></div>
                  <div className="metric"><span className="metric-label">Vehicles (context)</span><span className="metric-value mono">{metrics?.detections_by_class?.vehicle ?? detCounts.vehicle}</span></div>
                  <div className="metric"><span className="metric-label">Inference cap</span><span className="metric-value">max(w,h) &lt;= 640px (letterbox)</span></div>
                  <div className="metric"><span className="metric-label">Tracking</span><span className="metric-value">Linear velocity interpolation (dx,dy) between keyframes</span></div>
                  <div className="metric"><span className="metric-label">Face model</span><span className="metric-value">YuNet (face_detection_yunet_2023mar.onnx)</span></div>
                  <div className="metric"><span className="metric-label">Plate model</span><span className="metric-value">license_plate_yolo11n.onnx drop-in supported; this run used vehicle-ROI heuristic fallback</span></div>
                  <div className="metric"><span className="metric-label">Sharpness (Laplacian)</span><span className="metric-value mono">High (&gt;250) + zero plate: {metrics?.high_sharpness_zero_license_plate_frames_count ?? '—'} frames</span></div>
                </div>
                <div className="panel-section-title" style={{ marginTop: 12 }}>High-sharpness / zero-plate frames (Review targets)</div>
                <div className="seed-list">
                  {(metrics?.high_sharpness_zero_license_plate_frames_first_50 ?? []).length === 0 ? (
                    <div style={{ color: '#9AA3AD', fontSize: 12 }}>No sharpness anomalies loaded (load sample dataset).</div>
                  ) : (metrics?.high_sharpness_zero_license_plate_frames_first_50 ?? []).slice(0, 20).map((r) => (
                    <button key={r.frame_idx} className="seed-item" onClick={() => seekToFrame(r.frame_idx)}>
                      <span className="mono">f{r.frame_idx}</span>
                      <span>sharpness {r.sharpness.toFixed(0)}</span>
                      <span style={{ color: '#9AA3AD' }}>vehicles {r.vehicle_dets}</span>
                    </button>
                  ))}
                </div>
                <div className="panel-section-title" style={{ marginTop: 12 }}>Pre-seeded review timestamps</div>
                <div className="seed-list">
                  {SEEDED_REVIEWS.map((s) => (
                    <button key={s.frame_idx} className="seed-item" onClick={() => seekToFrame(s.frame_idx)}>
                      <span className="mono">f{s.frame_idx}</span>
                      <span style={{ color: '#E6E8EB' }}>{s.label}</span>
                      <span style={{ color: '#9AA3AD' }}>{s.note}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </aside>
      </div>

      {showExport && (
        <ExportModal issues={qaIssues} actionsCount={actions.length} frameCount={review.frames.length} onClose={() => setShowExport(false)} onExportQa={exportQaVerified} onExportCoco={exportCoco} onExportActions={exportActionsJsonl} />
      )}

      {zoomSrc && (
        <div className="modal-backdrop" onClick={(e) => { if (e.target === e.currentTarget) setZoomSrc(null); }}>
          <div className="modal" style={{ width: 'min(1400px, 96vw)' }}>
            <div className="modal-header">
              <div>
                <h2 className="modal-title">Frame Audit (Before vs. After)</h2>
                <p className="modal-sub">Raw unblurred frame (left) vs Stage 1 redacted output (right). Use this to verify plate/face redaction coverage.</p>
              </div>
              <button className="btn btn-icon" onClick={() => setZoomSrc(null)} aria-label="Close"><X size={16} /></button>
            </div>
            <img src={zoomSrc} alt="Before vs after audit frame" style={{ width: '100%', height: 'auto', border: '1px solid #2A2F36', background: '#0D0F12' }} />
          </div>
        </div>
      )}
    </div>
  );
}

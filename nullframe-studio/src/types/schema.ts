export type DetectionClass = 'face' | 'screen' | 'vehicle' | 'license_plate';
export type DetectionStatus = 'auto_redacted' | 'needs_qa' | 'manual_added' | 'approved';

export interface Detection {
  id: string;
  class: DetectionClass;
  confidence: number;
  status: DetectionStatus;
  bbox_xyxy: [number, number, number, number]; // [x1,y1,x2,y2] in source video pixels
  source?: 'model' | 'manual';
}

export interface FrameRecord {
  frame_idx: number;
  timestamp_sec: number;
  needs_qa: boolean;
  flag_reasons: string[];
  detections: Detection[];
  approved?: boolean; // QA reviewer action
}

export interface VideoMetadata {
  source_video: string;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_sec: number;
}

export interface QaReview {
  schema_version: string;
  video_metadata: VideoMetadata;
  redaction_config?: Record<string, unknown>;
  summary?: Record<string, unknown>;
  frames: FrameRecord[];
}

export type ActionVerb = 'pick' | 'place' | 'open' | 'close' | 'pour' | 'wipe' | 'inspect' | 'other';
export type Hand = 'left' | 'right' | 'both';

export interface ActionSegment {
  id: string;
  start_frame: number;
  end_frame: number;
  start_sec: number;
  end_sec: number;
  verb: ActionVerb;
  target_object: string;
  hand: Hand;
  asr_note: string;
  asr_language: 'en-IN' | 'te-IN' | 'other';
  qa_status: 'draft' | 'approved' | 'flagged';
}

export interface QaIssue {
  level: 'error' | 'warning';
  message: string;
  frame_idx?: number;
  segment_id?: string;
}

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionItem(BaseModel):
    track_id: Optional[int] = None
    class_id: int
    class_name: str
    category: str
    confidence: float
    bbox: BoundingBox
    bbox_norm: BoundingBox
    speed_kmh: Optional[float] = None
    speed_mps: Optional[float] = None
    speed_calibrated: Optional[bool] = None
    crossing_state: Optional[Literal["entry", "exit"]] = None


class TrajectoryPoint(BaseModel):
    x: float
    y: float
    area: float
    frame: int
    timestamp: float


class TrackedObjectRecord(BaseModel):
    track_id: int
    class_name: str
    category: str
    confidence: float
    max_confidence: float
    status: Literal["active", "lost", "completed"]
    first_seen_frame: int
    last_seen_frame: int
    total_frames: int
    bbox_norm: BoundingBox
    trajectory: List[TrajectoryPoint] = Field(default_factory=list)
    speed_kmh: Optional[float] = None
    max_speed_kmh: Optional[float] = None
    speed_calibrated: Optional[bool] = None
    last_crossing: Optional[Literal["entry", "exit"]] = None


class FrameDetectRequest(BaseModel):
    image_base64: str
    session_id: Optional[str] = None
    model: Optional[str] = None
    tracker: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.05, le=0.99)
    source_name: str = "Live Webcam Stream"


class FrameDetectionResponse(BaseModel):
    session_id: str
    frame_index: int
    timestamp: float
    inference_ms: float
    fps: float
    frame_width: int
    frame_height: int
    model_name: Optional[str] = None
    tracker_name: Optional[str] = None
    detections: List[DetectionItem]
    active_tracks: List[TrackedObjectRecord]
    category_counts: Dict[str, int]
    class_counts: Optional[Dict[str, int]] = None
    total_detections_cumulative: Optional[int] = None
    people_count: Optional[int] = None
    people_total_unique: Optional[int] = None
    vehicle_count: Optional[int] = None
    vehicle_total_unique: Optional[int] = None
    vehicle_breakdown: Optional[Dict[str, int]] = None
    vehicle_breakdown_unique: Optional[Dict[str, int]] = None
    entry_count: Optional[int] = None
    exit_count: Optional[int] = None
    average_confidence: Optional[float] = None
    unique_track_count: int


class SettingsUpdateRequest(BaseModel):
    confidence_threshold: float = Field(default=0.35, ge=0.05, le=0.99)
    yolo_model: str = "yolo11n.pt"
    tracker_algorithm: Literal["bytetrack", "botsort"] = "botsort"
    detection_fps: int = Field(default=12, ge=1, le=60)

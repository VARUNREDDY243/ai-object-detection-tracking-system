import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import cv2

from database import STORAGE_DIR, save_session
from tracker import TrackingSessionState

UPLOADS_DIR = STORAGE_DIR / "uploads"
PROCESSED_DIR = STORAGE_DIR / "processed"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


class VideoJobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def get_output_path(self, job_id: str) -> Optional[Path]:
        candidate = PROCESSED_DIR / f"{job_id}.mp4"
        return candidate if candidate.exists() else None

    def start_job(
        self,
        input_path: Path,
        original_filename: str,
        model_name: str,
        tracker_name: str,
        confidence: float,
        counting_line: Optional[Dict[str, Any]] = None,
        speed_calibration: Optional[Dict[str, Any]] = None,
        alert_settings: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        job_id = str(uuid.uuid4())
        session_id = str(uuid.uuid4())

        initial_state: Dict[str, Any] = {
            "job_id": job_id,
            "session_id": session_id,
            "filename": original_filename,
            "status": "queued",
            "progress": 0.0,
            "processed_frames": 0,
            "total_frames": 0,
            "fps": 0.0,
            "width": 0,
            "height": 0,
            "total_detections": 0,
            "unique_tracks": 0,
            "average_confidence": 0.0,
            "category_counts": {},
            "people_total_unique": 0,
            "vehicle_total_unique": 0,
            "vehicle_breakdown_unique": {"car": 0, "bike": 0, "bus": 0, "truck": 0},
            "entry_count": 0,
            "exit_count": 0,
            "alerts_count": 0,
            "active_tracks": [],
            "timeline": [],
            "download_url": f"/api/video/download/{job_id}",
            "error": None,
        }

        with self._lock:
            self._jobs[job_id] = initial_state

        worker = threading.Thread(
            target=self._run_processing,
            args=(
                job_id,
                session_id,
                input_path,
                original_filename,
                model_name,
                tracker_name,
                confidence,
                counting_line,
                speed_calibration,
                alert_settings,
            ),
            daemon=True,
        )
        worker.start()
        return dict(initial_state)

    def _update(self, job_id: str, patch: Dict[str, Any]) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(patch)

    def _run_processing(
        self,
        job_id: str,
        session_id: str,
        input_path: Path,
        original_filename: str,
        model_name: str,
        tracker_name: str,
        confidence: float,
        counting_line: Optional[Dict[str, Any]] = None,
        speed_calibration: Optional[Dict[str, Any]] = None,
        alert_settings: Optional[Dict[str, Any]] = None,
    ) -> None:
        cap: Optional[cv2.VideoCapture] = None
        writer: Optional[cv2.VideoWriter] = None
        output_path = PROCESSED_DIR / f"{job_id}.mp4"

        try:
            self._update(job_id, {"status": "processing", "progress": 1.0})

            cap = cv2.VideoCapture(str(input_path))
            if not cap.isOpened():
                raise RuntimeError("OpenCV failed to open the uploaded video file.")

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps <= 0 or fps > 120:
                fps = 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

            self._update(
                job_id,
                {
                    "fps": round(fps, 2),
                    "width": width,
                    "height": height,
                    "total_frames": total_frames,
                },
            )

            # Prefer H.264 (avc1/H264) for browser HTML5 playback, fall back to mp4v
            writer = None
            for codec in ("avc1", "H264", "mp4v"):
                candidate = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*codec),
                    fps,
                    (width, height),
                )
                if candidate.isOpened():
                    writer = candidate
                    break
                candidate.release()
            if writer is None or not writer.isOpened():
                raise RuntimeError("OpenCV VideoWriter could not initialize MP4 output.")

            tracker_state = TrackingSessionState(
                session_id=session_id,
                source_type="video",
                source_name=original_filename,
                model_name=model_name,
                tracker_name=tracker_name,
                confidence=confidence,
                counting_line=counting_line,
                speed_calibration=speed_calibration,
                alert_settings=alert_settings,
            )

            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1

                _, detections = tracker_state.process_frame(
                    frame,
                    confidence_override=confidence,
                    fps_hint=fps,
                )
                annotated = tracker_state.annotate_frame(frame, detections)
                writer.write(annotated)

                if frame_idx % 3 == 0 or frame_idx == total_frames:
                    pct = (
                        min(99.0, (frame_idx / total_frames) * 100.0)
                        if total_frames > 0
                        else 50.0
                    )
                    avg_conf = (
                        tracker_state.confidence_sum / tracker_state.total_detections
                        if tracker_state.total_detections > 0
                        else 0.0
                    )
                    self._update(
                        job_id,
                        {
                            "progress": round(pct, 1),
                            "processed_frames": frame_idx,
                            "total_frames": max(total_frames, frame_idx),
                            "total_detections": tracker_state.total_detections,
                            "unique_tracks": len(tracker_state.tracks),
                            "average_confidence": round(avg_conf, 4),
                            "category_counts": dict(tracker_state.category_totals),
                            "people_total_unique": len(tracker_state.unique_people_ids),
                            "vehicle_total_unique": sum(
                                len(v) for v in tracker_state.unique_vehicle_ids.values()
                            ),
                            "vehicle_breakdown_unique": {
                                k: len(v)
                                for k, v in tracker_state.unique_vehicle_ids.items()
                            },
                            "entry_count": tracker_state.entry_count,
                            "exit_count": tracker_state.exit_count,
                            "alerts_count": len(tracker_state.alerts),
                        },
                    )

            writer.release()
            writer = None
            cap.release()
            cap = None

            download_url = f"/api/video/download/{job_id}"
            session_record = tracker_state.to_session_record(download_url=download_url)
            save_session(session_record)

            self._update(
                job_id,
                {
                    "status": "completed",
                    "progress": 100.0,
                    "processed_frames": session_record["total_frames"],
                    "total_frames": session_record["total_frames"],
                    "total_detections": session_record["total_detections"],
                    "unique_tracks": session_record["unique_tracks"],
                    "average_confidence": session_record["average_confidence"],
                    "category_counts": session_record["category_counts"],
                    "people_total_unique": session_record["people_total_unique"],
                    "vehicle_total_unique": session_record["vehicle_total_unique"],
                    "vehicle_breakdown_unique": session_record["vehicle_breakdown_unique"],
                    "entry_count": session_record["entry_count"],
                    "exit_count": session_record["exit_count"],
                    "alerts_count": len(session_record.get("alerts", [])),
                    "heatmap": session_record.get("heatmap"),
                    "active_tracks": session_record["tracks"],
                    "timeline": session_record["timeline"],
                    "download_url": download_url,
                },
            )
        except Exception as exc:
            self._update(
                job_id,
                {
                    "status": "failed",
                    "error": str(exc),
                },
            )
        finally:
            if writer is not None:
                writer.release()
            if cap is not None:
                cap.release()
            try:
                if input_path.exists():
                    input_path.unlink()
            except OSError:
                pass

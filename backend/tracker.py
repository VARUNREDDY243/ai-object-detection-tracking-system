import base64
import math
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

ALLOWED_MODELS = {
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt",
    "yolo11l.pt",
    "yolo11x.pt",
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
    "yolov8l.pt",
    "yolov8x.pt",
}

ALLOWED_TRACKERS = {
    "botsort": "botsort.yaml",
    "bytetrack": "bytetrack.yaml",
}

ANIMAL_CLASSES = {
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
}

CATEGORY_BGR = {
    "person": (238, 211, 34),   # Cyan
    "car": (246, 130, 59),      # Electric Blue
    "bike": (129, 185, 16),     # Emerald
    "bus": (11, 158, 245),      # Amber
    "truck": (247, 85, 168),    # Purple
    "animal": (94, 63, 244),    # Rose
    "other": (184, 163, 148),   # Slate
}

DEFAULT_COUNTING_LINE = {
    "enabled": True,
    "orientation": "horizontal",
    "position": 0.55,
    "invertDirection": False,
}

DEFAULT_SPEED_CALIBRATION = {
    "enabled": True,
    "calibrated": False,
    "pixelsPerMeter": 35.0,
    "unit": "km/h",
}

DEFAULT_ALERT_SETTINGS = {
    "enabled": True,
    "watchCategories": ["person", "car", "truck"],
    "minConfidence": 0.55,
    "triggerOnLineCrossing": True,
    "speedLimitKmh": 0.0,
    "soundEnabled": False,
    "cooldownSec": 8.0,
}

HEATMAP_COLS = 24
HEATMAP_ROWS = 16


def map_class_to_category(class_name: str) -> str:
    lower = class_name.lower()
    if lower == "person":
        return "person"
    if lower == "car":
        return "car"
    if lower in {"bicycle", "motorcycle"}:
        return "bike"
    if lower == "bus":
        return "bus"
    if lower == "truck":
        return "truck"
    if lower in ANIMAL_CLASSES:
        return "animal"
    return "other"


def decode_image_bytes(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Unable to decode uploaded JPEG/PNG frame bytes.")
    return frame


def decode_base64_frame(image_base64: str) -> np.ndarray:
    if "," in image_base64:
        image_base64 = image_base64.split(",", 1)[1]
    raw = base64.b64decode(image_base64)
    return decode_image_bytes(raw)


class TrackingSessionState:
    """
    Dedicated Ultralytics YOLO + BoT-SORT/ByteTrack session state computing real:
    - People & vehicle counting (live + unique tracked IDs)
    - Object movement trails
    - Entry & exit virtual counting line crossings
    - Frame-timestamp speed estimation (calibrated vs approximate)
    - Smart rule-based detection alerts
    - 2D spatial movement heatmap accumulation
    """

    def __init__(
        self,
        session_id: Optional[str] = None,
        source_type: str = "webcam",
        source_name: str = "Live Webcam Stream",
        model_name: str = "yolo11n.pt",
        tracker_name: str = "botsort",
        confidence: float = 0.35,
        counting_line: Optional[Dict[str, Any]] = None,
        speed_calibration: Optional[Dict[str, Any]] = None,
        alert_settings: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.session_id = session_id or str(uuid.uuid4())
        self.source_type = source_type
        self.source_name = source_name
        self.model_name = model_name if model_name in ALLOWED_MODELS else "yolo11n.pt"
        self.tracker_name = tracker_name if tracker_name in ALLOWED_TRACKERS else "botsort"
        self.tracker_yaml = ALLOWED_TRACKERS[self.tracker_name]
        self.confidence = float(confidence)
        self.created_at = datetime.now(timezone.utc).isoformat()

        self.counting_line = {**DEFAULT_COUNTING_LINE, **(counting_line or {})}
        self.speed_calibration = {**DEFAULT_SPEED_CALIBRATION, **(speed_calibration or {})}
        self.alert_settings = {**DEFAULT_ALERT_SETTINGS, **(alert_settings or {})}

        # Dedicated YOLO11/YOLOv8 instance keeps BoT-SORT/ByteTrack state isolated per session
        self.model = YOLO(self.model_name)

        self.frame_index = 0
        self.total_detections = 0
        self.confidence_sum = 0.0
        self.category_totals: Dict[str, int] = {}
        self.tracks: Dict[int, Dict[str, Any]] = {}
        self.unique_people_ids: Set[int] = set()
        self.unique_vehicle_ids: Dict[str, Set[int]] = {
            "car": set(),
            "bike": set(),
            "bus": set(),
            "truck": set(),
        }
        self.track_motion: Dict[int, Dict[str, Any]] = {}
        self.entry_count = 0
        self.exit_count = 0
        self.recent_crossings: List[Dict[str, Any]] = []
        self.alerts: List[Dict[str, Any]] = []
        self.alert_seq = 0
        self.alert_cooldowns: Dict[str, float] = {}
        self.heatmap_cells: List[int] = [0] * (HEATMAP_COLS * HEATMAP_ROWS)
        self.heatmap_max = 0
        self.speed_sample_sum = 0.0
        self.speed_sample_count = 0
        self.max_speed_kmh = 0.0
        self.timeline: List[Dict[str, Any]] = []
        self.last_frame_ts = time.perf_counter()
        self.sim_time_sec = 0.0

    def update_runtime_configs(
        self,
        counting_line: Optional[Dict[str, Any]] = None,
        speed_calibration: Optional[Dict[str, Any]] = None,
        alert_settings: Optional[Dict[str, Any]] = None,
    ) -> None:
        if counting_line:
            self.counting_line = {**self.counting_line, **counting_line}
        if speed_calibration:
            self.speed_calibration = {**self.speed_calibration, **speed_calibration}
        if alert_settings:
            self.alert_settings = {**self.alert_settings, **alert_settings}

    def _get_line_side(self, cx_norm: float, cy_norm: float) -> int:
        orient = self.counting_line.get("orientation", "horizontal")
        pos = float(self.counting_line.get("position", 0.55))
        coord = cy_norm if orient == "horizontal" else cx_norm
        delta = coord - pos
        if abs(delta) < 0.004:
            return 0
        return 1 if delta > 0 else -1

    def _accumulate_heatmap(self, cx_norm: float, cy_norm: float) -> None:
        col = min(HEATMAP_COLS - 1, max(0, int(cx_norm * HEATMAP_COLS)))
        row = min(HEATMAP_ROWS - 1, max(0, int(cy_norm * HEATMAP_ROWS)))
        idx = row * HEATMAP_COLS + col
        self.heatmap_cells[idx] += 1
        if self.heatmap_cells[idx] > self.heatmap_max:
            self.heatmap_max = self.heatmap_cells[idx]

    def _maybe_emit_alert(
        self,
        key: str,
        alert_data: Dict[str, Any],
        now_wall: float,
        cooldown_sec: float,
        frame_alerts: List[Dict[str, Any]],
    ) -> None:
        prev = self.alert_cooldowns.get(key, -1e9)
        if now_wall - prev < max(1.0, cooldown_sec):
            return
        self.alert_cooldowns[key] = now_wall
        self.alert_seq += 1
        record = {
            "id": f"al-{self.frame_index}-{self.alert_seq}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **alert_data,
        }
        self.alerts.insert(0, record)
        if len(self.alerts) > 150:
            self.alerts = self.alerts[:150]
        frame_alerts.append(record)

    def process_frame(
        self,
        frame: np.ndarray,
        confidence_override: Optional[float] = None,
        fps_hint: Optional[float] = None,
        counting_line: Optional[Dict[str, Any]] = None,
        speed_calibration: Optional[Dict[str, Any]] = None,
        alert_settings: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        self.update_runtime_configs(counting_line, speed_calibration, alert_settings)
        conf = (
            float(confidence_override)
            if confidence_override is not None
            else self.confidence
        )
        self.confidence = conf
        self.frame_index += 1
        height, width = frame.shape[:2]

        t0 = time.perf_counter()
        results = self.model.track(
            frame,
            persist=True,
            conf=conf,
            tracker=self.tracker_yaml,
            verbose=False,
        )
        t1 = time.perf_counter()
        inference_ms = (t1 - t0) * 1000.0

        now = t1
        dt_real = max(1e-4, now - self.last_frame_ts)
        self.last_frame_ts = now
        measured_fps = min(120.0, 1.0 / dt_real)
        dt_step = (1.0 / float(fps_hint)) if fps_hint and fps_hint > 0 else dt_real
        self.sim_time_sec += dt_step
        now_wall = time.time()

        detections: List[Dict[str, Any]] = []
        frame_cat_counts: Dict[str, int] = {}
        frame_alerts: List[Dict[str, Any]] = []
        seen_ids_this_frame: Set[int] = set()

        speed_enabled = bool(self.speed_calibration.get("enabled", True))
        speed_calibrated = bool(self.speed_calibration.get("calibrated", False))
        ppm = max(1.0, float(self.speed_calibration.get("pixelsPerMeter", 35.0)))
        line_enabled = bool(self.counting_line.get("enabled", True))
        line_invert = bool(self.counting_line.get("invertDirection", False))
        alerts_enabled = bool(self.alert_settings.get("enabled", True))
        watch_cats = set(self.alert_settings.get("watchCategories", ["person", "car", "truck"]))
        alert_min_conf = float(self.alert_settings.get("minConfidence", 0.55))
        alert_on_cross = bool(self.alert_settings.get("triggerOnLineCrossing", True))
        speed_limit = float(self.alert_settings.get("speedLimitKmh", 0.0))
        cooldown_sec = float(self.alert_settings.get("cooldownSec", 8.0))

        result = results[0] if results else None
        names = result.names if result is not None else self.model.names

        if result is not None and result.boxes is not None and len(result.boxes) > 0:
            boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)
            track_ids = (
                result.boxes.id.cpu().numpy().astype(int)
                if result.boxes.id is not None
                else [None] * len(boxes_xyxy)
            )

            for xyxy, score, cid, tid in zip(boxes_xyxy, confs, cls_ids, track_ids):
                x1, y1, x2, y2 = [float(v) for v in xyxy]
                class_name = str(names.get(int(cid), str(cid)))
                category = map_class_to_category(class_name)
                score_f = float(score)

                nx1 = max(0.0, min(1.0, x1 / max(width, 1)))
                ny1 = max(0.0, min(1.0, y1 / max(height, 1)))
                nx2 = max(0.0, min(1.0, x2 / max(width, 1)))
                ny2 = max(0.0, min(1.0, y2 / max(height, 1)))
                cx_norm = (nx1 + nx2) / 2.0
                cy_center = (ny1 + ny2) / 2.0
                px_x = cx_norm * width
                px_y = ny2 * height

                self._accumulate_heatmap(cx_norm, cy_center)

                track_int = int(tid) if tid is not None else None
                speed_kmh: Optional[float] = None
                speed_mps: Optional[float] = None
                crossing_event: Optional[Dict[str, Any]] = None
                last_crossing: Optional[str] = None

                if track_int is not None:
                    seen_ids_this_frame.add(track_int)
                    if category == "person":
                        self.unique_people_ids.add(track_int)
                    elif category in self.unique_vehicle_ids:
                        self.unique_vehicle_ids[category].add(track_int)

                    motion = self.track_motion.get(track_int)
                    if motion is None:
                        motion = {
                            "last_px_x": px_x,
                            "last_px_y": px_y,
                            "last_time": self.sim_time_sec,
                            "ema_mps": None,
                            "last_side": 0,
                            "last_cross_frame": -999,
                            "last_crossing": None,
                        }
                        self.track_motion[track_int] = motion
                    else:
                        if speed_enabled:
                            dt_track = max(0.02, self.sim_time_sec - motion["last_time"])
                            dist_px = math.hypot(
                                px_x - motion["last_px_x"], px_y - motion["last_px_y"]
                            )
                            inst_mps = 0.0 if dist_px < 2.2 else (dist_px / ppm) / dt_track
                            inst_mps = min(60.0, inst_mps)
                            prev_ema = motion["ema_mps"]
                            ema_mps = (
                                inst_mps
                                if prev_ema is None
                                else (prev_ema * 0.65 + inst_mps * 0.35)
                            )
                            motion["ema_mps"] = ema_mps
                            speed_mps = round(ema_mps, 2)
                            speed_kmh = round(ema_mps * 3.6, 1)
                            if speed_kmh > 0.3:
                                self.speed_sample_sum += speed_kmh
                                self.speed_sample_count += 1
                                if speed_kmh > self.max_speed_kmh:
                                    self.max_speed_kmh = speed_kmh

                        motion["last_px_x"] = px_x
                        motion["last_px_y"] = px_y
                        motion["last_time"] = self.sim_time_sec

                    if line_enabled:
                        curr_side = self._get_line_side(cx_norm, cy_center)
                        if curr_side != 0:
                            if (
                                motion["last_side"] != 0
                                and motion["last_side"] != curr_side
                                and self.frame_index - motion["last_cross_frame"] >= 8
                            ):
                                direction = (
                                    "entry" if motion["last_side"] < curr_side else "exit"
                                )
                                if line_invert:
                                    direction = "exit" if direction == "entry" else "entry"
                                if direction == "entry":
                                    self.entry_count += 1
                                else:
                                    self.exit_count += 1
                                motion["last_cross_frame"] = self.frame_index
                                motion["last_crossing"] = direction
                                crossing_event = {
                                    "id": f"cr-{self.frame_index}-{track_int}",
                                    "track_id": track_int,
                                    "class_name": class_name,
                                    "category": category,
                                    "direction": direction,
                                    "frame": self.frame_index,
                                    "timestamp": datetime.now(timezone.utc).isoformat(),
                                }
                                self.recent_crossings.insert(0, crossing_event)
                                if len(self.recent_crossings) > 30:
                                    self.recent_crossings = self.recent_crossings[:30]
                            motion["last_side"] = curr_side
                    last_crossing = motion.get("last_crossing")

                # Smart Detection Alerts
                if alerts_enabled:
                    if category in watch_cats and score_f >= alert_min_conf:
                        self._maybe_emit_alert(
                            f"cat:{category}:{track_int}",
                            {
                                "type": "category",
                                "severity": "warning" if category == "person" else "info",
                                "track_id": track_int,
                                "class_name": class_name,
                                "category": category,
                                "confidence": round(score_f, 4),
                                "message": f"{class_name.upper()} detected (ID #{track_int}, {round(score_f * 100)}% conf)",
                            },
                            now_wall,
                            cooldown_sec,
                            frame_alerts,
                        )
                    if alert_on_cross and crossing_event is not None:
                        self._maybe_emit_alert(
                            f"cross:{track_int}:{crossing_event['direction']}",
                            {
                                "type": "line_crossing",
                                "severity": "warning"
                                if crossing_event["direction"] == "entry"
                                else "info",
                                "track_id": track_int,
                                "class_name": class_name,
                                "category": category,
                                "confidence": round(score_f, 4),
                                "message": f"{class_name.upper()} #{track_int} crossed virtual gate ({crossing_event['direction'].upper()})",
                            },
                            now_wall,
                            min(3.0, cooldown_sec),
                            frame_alerts,
                        )
                    if speed_limit > 0 and speed_kmh is not None and speed_kmh >= speed_limit:
                        approx_tag = "" if speed_calibrated else " (approx)"
                        self._maybe_emit_alert(
                            f"speed:{track_int}",
                            {
                                "type": "speed",
                                "severity": "critical",
                                "track_id": track_int,
                                "class_name": class_name,
                                "category": category,
                                "confidence": round(score_f, 4),
                                "message": f"Speed limit exceeded: {class_name} #{track_int} at {speed_kmh:.1f} km/h{approx_tag}",
                            },
                            now_wall,
                            cooldown_sec,
                            frame_alerts,
                        )

                det_item = {
                    "track_id": track_int,
                    "class_id": int(cid),
                    "class_name": class_name,
                    "category": category,
                    "confidence": round(score_f, 4),
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "bbox_norm": {"x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2},
                    "speed_kmh": speed_kmh,
                    "speed_mps": speed_mps,
                    "speed_calibrated": speed_calibrated,
                    "crossing_state": last_crossing,
                }
                detections.append(det_item)

                self.total_detections += 1
                self.confidence_sum += score_f
                frame_cat_counts[category] = frame_cat_counts.get(category, 0) + 1
                self.category_totals[category] = self.category_totals.get(category, 0) + 1

                if track_int is not None:
                    area = max(0.0001, (nx2 - nx1) * (ny2 - ny1))
                    traj_pt = {
                        "x": round(cx_norm, 4),
                        "y": round(ny2, 4),
                        "area": round(area, 5),
                        "frame": self.frame_index,
                        "timestamp": round(now, 3),
                    }
                    if track_int not in self.tracks:
                        self.tracks[track_int] = {
                            "track_id": track_int,
                            "class_name": class_name,
                            "category": category,
                            "confidence": round(score_f, 4),
                            "max_confidence": round(score_f, 4),
                            "status": "active",
                            "first_seen_frame": self.frame_index,
                            "last_seen_frame": self.frame_index,
                            "total_frames": 1,
                            "bbox_norm": det_item["bbox_norm"],
                            "trajectory": [traj_pt],
                            "speed_kmh": speed_kmh,
                            "max_speed_kmh": speed_kmh or 0.0,
                            "speed_calibrated": speed_calibrated,
                            "last_crossing": last_crossing,
                        }
                    else:
                        tr = self.tracks[track_int]
                        tr["class_name"] = class_name
                        tr["category"] = category
                        tr["confidence"] = round(score_f, 4)
                        tr["max_confidence"] = round(max(tr["max_confidence"], score_f), 4)
                        tr["status"] = "active"
                        tr["last_seen_frame"] = self.frame_index
                        tr["total_frames"] += 1
                        tr["bbox_norm"] = det_item["bbox_norm"]
                        tr["speed_kmh"] = speed_kmh
                        tr["max_speed_kmh"] = round(
                            max(float(tr.get("max_speed_kmh") or 0.0), float(speed_kmh or 0.0)),
                            1,
                        )
                        tr["speed_calibrated"] = speed_calibrated
                        tr["last_crossing"] = last_crossing
                        tr["trajectory"].append(traj_pt)
                        if len(tr["trajectory"]) > 120:
                            tr["trajectory"] = tr["trajectory"][-120:]

        # Mark previously seen tracks not in current frame as lost
        for tid, tr in self.tracks.items():
            if tid not in seen_ids_this_frame:
                tr["status"] = "lost"

        vehicle_breakdown = {
            "car": frame_cat_counts.get("car", 0),
            "bike": frame_cat_counts.get("bike", 0),
            "bus": frame_cat_counts.get("bus", 0),
            "truck": frame_cat_counts.get("truck", 0),
        }
        vehicle_breakdown_unique = {
            k: len(v) for k, v in self.unique_vehicle_ids.items()
        }
        frame_vehicles = sum(vehicle_breakdown.values())
        unique_vehicles_total = sum(vehicle_breakdown_unique.values())

        # Sample timeline points (keep compact for long videos)
        if self.frame_index <= 120 or self.frame_index % 5 == 0:
            self.timeline.append(
                {
                    "frame": self.frame_index,
                    "time_sec": round(
                        self.frame_index / max(fps_hint or measured_fps or 15.0, 1.0), 2
                    ),
                    "total": len(detections),
                    "people": frame_cat_counts.get("person", 0),
                    "vehicles": frame_vehicles,
                    "cars": vehicle_breakdown["car"],
                    "bikes": vehicle_breakdown["bike"],
                    "buses": vehicle_breakdown["bus"],
                    "trucks": vehicle_breakdown["truck"],
                    "animals": frame_cat_counts.get("animal", 0),
                    "other": frame_cat_counts.get("other", 0),
                }
            )
            if len(self.timeline) > 240:
                self.timeline = self.timeline[::2]

        active_tracks_list = list(self.tracks.values())
        frame_class_counts: Dict[str, int] = {}
        for d in detections:
            cname = d["class_name"]
            frame_class_counts[cname] = frame_class_counts.get(cname, 0) + 1

        avg_conf = (
            self.confidence_sum / self.total_detections
            if self.total_detections > 0
            else 0.0
        )

        heatmap_payload = {
            "cols": HEATMAP_COLS,
            "rows": HEATMAP_ROWS,
            "cells": list(self.heatmap_cells),
            "max_value": self.heatmap_max,
        }

        response = {
            "session_id": self.session_id,
            "frame_index": self.frame_index,
            "timestamp": round(now_wall, 3),
            "inference_ms": round(inference_ms, 2),
            "fps": round(measured_fps, 1),
            "frame_width": width,
            "frame_height": height,
            "model_name": self.model_name,
            "tracker_name": self.tracker_name,
            "detections": detections,
            "active_tracks": active_tracks_list,
            "category_counts": frame_cat_counts,
            "class_counts": frame_class_counts,
            "total_detections_cumulative": self.total_detections,
            "people_count": frame_cat_counts.get("person", 0),
            "people_total_unique": len(self.unique_people_ids),
            "vehicle_count": frame_vehicles,
            "vehicle_total_unique": unique_vehicles_total,
            "vehicle_breakdown": vehicle_breakdown,
            "vehicle_breakdown_unique": vehicle_breakdown_unique,
            "entry_count": self.entry_count,
            "exit_count": self.exit_count,
            "recent_crossings": list(self.recent_crossings[:10]),
            "new_alerts": frame_alerts,
            "heatmap": heatmap_payload,
            "average_confidence": round(avg_conf, 4),
            "unique_track_count": len(self.tracks),
        }
        return response, detections

    def annotate_frame(
        self, frame: np.ndarray, detections: List[Dict[str, Any]]
    ) -> np.ndarray:
        out = frame.copy()
        height, width = out.shape[:2]

        # Draw virtual counting line if enabled
        if self.counting_line.get("enabled", True):
            orient = self.counting_line.get("orientation", "horizontal")
            pos = float(self.counting_line.get("position", 0.55))
            if orient == "horizontal":
                ly = int(pos * height)
                cv2.line(out, (0, ly), (width, ly), (238, 211, 34), 2, cv2.LINE_AA)
                label_pos = (12, max(24, ly - 10))
            else:
                lx = int(pos * width)
                cv2.line(out, (lx, 0), (lx, height), (238, 211, 34), 2, cv2.LINE_AA)
                label_pos = (min(width - 220, lx + 10), 28)

            gate_label = f"GATE IN:{self.entry_count} OUT:{self.exit_count}"
            cv2.putText(
                out,
                gate_label,
                label_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (238, 211, 34),
                2,
                cv2.LINE_AA,
            )

        # Draw movement trajectories
        for tr in self.tracks.values():
            if tr["status"] != "active" or len(tr["trajectory"]) < 2:
                continue
            color = CATEGORY_BGR.get(tr["category"], (238, 211, 34))
            pts = np.array(
                [
                    [int(p["x"] * width), int(p["y"] * height)]
                    for p in tr["trajectory"][-30:]
                ],
                dtype=np.int32,
            )
            cv2.polylines(out, [pts], False, color, 2, cv2.LINE_AA)

        # Draw bounding boxes + tracking IDs + confidence scores + speed
        speed_unit = self.speed_calibration.get("unit", "km/h")
        for det in detections:
            b = det["bbox"]
            x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
            color = CATEGORY_BGR.get(det["category"], (238, 211, 34))

            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            tid_str = f"#{det['track_id']} " if det["track_id"] is not None else ""
            speed_part = ""
            if det.get("speed_kmh") is not None and det["speed_kmh"] > 0.4:
                val = (
                    f"{det.get('speed_mps', det['speed_kmh'] / 3.6):.1f} m/s"
                    if speed_unit == "m/s"
                    else f"{det['speed_kmh']:.1f} km/h"
                )
                speed_part = f" {val}" if det.get("speed_calibrated") else f" ~{val}"

            label = f"{tid_str}{det['class_name']} {det['confidence'] * 100:.0f}%{speed_part}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_y = max(y1 - 8, th + 8)
            cv2.rectangle(
                out,
                (x1, label_y - th - 6),
                (x1 + tw + 10, label_y + 4),
                (12, 18, 34),
                -1,
            )
            cv2.rectangle(
                out,
                (x1, label_y - th - 6),
                (x1 + tw + 10, label_y + 4),
                color,
                1,
            )
            cv2.putText(
                out,
                label,
                (x1 + 5, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (245, 250, 255),
                1,
                cv2.LINE_AA,
            )
        return out

    def to_session_record(self, download_url: Optional[str] = None) -> Dict[str, Any]:
        avg_conf = (
            self.confidence_sum / self.total_detections
            if self.total_detections > 0
            else 0.0
        )
        avg_speed = (
            self.speed_sample_sum / self.speed_sample_count
            if self.speed_sample_count > 0
            else 0.0
        )
        finalized_tracks = []
        for tr in self.tracks.values():
            copy_tr = dict(tr)
            copy_tr["status"] = "completed"
            finalized_tracks.append(copy_tr)

        vehicle_breakdown_unique = {
            k: len(v) for k, v in self.unique_vehicle_ids.items()
        }

        return {
            "id": self.session_id,
            "source_type": self.source_type,
            "source_name": self.source_name,
            "created_at": self.created_at,
            "model_name": self.model_name,
            "tracker_name": self.tracker_name,
            "confidence_threshold": self.confidence,
            "total_frames": self.frame_index,
            "total_detections": self.total_detections,
            "unique_tracks": len(self.tracks),
            "average_confidence": round(avg_conf, 4),
            "category_counts": self.category_totals,
            "people_total_unique": len(self.unique_people_ids),
            "vehicle_total_unique": sum(vehicle_breakdown_unique.values()),
            "vehicle_breakdown_unique": vehicle_breakdown_unique,
            "entry_count": self.entry_count,
            "exit_count": self.exit_count,
            "avg_speed_kmh": round(avg_speed, 1),
            "max_speed_kmh": round(self.max_speed_kmh, 1),
            "speed_calibrated": bool(self.speed_calibration.get("calibrated", False)),
            "alerts": self.alerts[:60],
            "heatmap": {
                "cols": HEATMAP_COLS,
                "rows": HEATMAP_ROWS,
                "cells": list(self.heatmap_cells),
                "max_value": self.heatmap_max,
            }
            if self.heatmap_max > 0
            else None,
            "tracks": finalized_tracks,
            "timeline": self.timeline,
            "download_url": download_url,
        }

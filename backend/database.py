import csv
import io
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

STORAGE_DIR = Path(__file__).resolve().parent / "storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = STORAGE_DIR / "vision_lab.db"

CATEGORY_DISPLAY = {
    "person": "People",
    "car": "Cars",
    "bike": "Bikes",
    "bus": "Buses",
    "truck": "Trucks",
    "animal": "Animals",
    "other": "Other",
}


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                source_type TEXT NOT NULL,
                source_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                model_name TEXT NOT NULL,
                tracker_name TEXT NOT NULL,
                confidence_threshold REAL NOT NULL,
                total_frames INTEGER NOT NULL,
                total_detections INTEGER NOT NULL,
                unique_tracks INTEGER NOT NULL,
                average_confidence REAL NOT NULL,
                category_counts_json TEXT NOT NULL,
                tracks_json TEXT NOT NULL,
                timeline_json TEXT NOT NULL,
                download_url TEXT,
                metadata_json TEXT
            )
            """
        )
        # Non-destructive migration for existing SQLite databases
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
        }
        if "metadata_json" not in cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN metadata_json TEXT")
        conn.commit()


def _row_to_session(row: sqlite3.Row) -> Dict[str, Any]:
    meta_raw = row["metadata_json"] if "metadata_json" in row.keys() else None
    meta = json.loads(meta_raw) if meta_raw else {}
    category_counts = json.loads(row["category_counts_json"] or "{}")
    tracks = json.loads(row["tracks_json"] or "[]")

    if "people_total_unique" in meta:
        people_unique = int(meta.get("people_total_unique") or 0)
    else:
        people_unique = len(
            {
                t.get("track_id")
                for t in tracks
                if isinstance(t, dict) and t.get("category") == "person"
            }
        )

    if "vehicle_breakdown_unique" in meta and isinstance(
        meta.get("vehicle_breakdown_unique"), dict
    ):
        v_break = {
            "car": int(meta["vehicle_breakdown_unique"].get("car") or 0),
            "bike": int(meta["vehicle_breakdown_unique"].get("bike") or 0),
            "bus": int(meta["vehicle_breakdown_unique"].get("bus") or 0),
            "truck": int(meta["vehicle_breakdown_unique"].get("truck") or 0),
        }
    else:
        v_break = {
            cat: len(
                {
                    t.get("track_id")
                    for t in tracks
                    if isinstance(t, dict) and t.get("category") == cat
                }
            )
            for cat in ("car", "bike", "bus", "truck")
        }

    if "vehicle_total_unique" in meta:
        vehicles_unique = int(meta.get("vehicle_total_unique") or 0)
    else:
        vehicles_unique = sum(v_break.values())

    return {
        "id": row["id"],
        "source_type": row["source_type"],
        "source_name": row["source_name"],
        "created_at": row["created_at"],
        "model_name": row["model_name"],
        "tracker_name": row["tracker_name"],
        "confidence_threshold": row["confidence_threshold"],
        "total_frames": row["total_frames"],
        "total_detections": row["total_detections"],
        "unique_tracks": row["unique_tracks"],
        "average_confidence": row["average_confidence"],
        "category_counts": category_counts,
        "people_total_unique": people_unique,
        "vehicle_total_unique": vehicles_unique,
        "vehicle_breakdown_unique": v_break,
        "entry_count": int(meta.get("entry_count") or 0),
        "exit_count": int(meta.get("exit_count") or 0),
        "avg_speed_kmh": float(meta.get("avg_speed_kmh") or 0.0),
        "max_speed_kmh": float(meta.get("max_speed_kmh") or 0.0),
        "speed_calibrated": bool(meta.get("speed_calibrated", False)),
        "alerts": meta.get("alerts") or [],
        "heatmap": meta.get("heatmap"),
        "tracks": tracks,
        "timeline": json.loads(row["timeline_json"] or "[]"),
        "download_url": row["download_url"],
    }


def save_session(session: Dict[str, Any]) -> None:
    meta = {
        "people_total_unique": int(session.get("people_total_unique", 0)),
        "vehicle_total_unique": int(session.get("vehicle_total_unique", 0)),
        "vehicle_breakdown_unique": session.get(
            "vehicle_breakdown_unique", {"car": 0, "bike": 0, "bus": 0, "truck": 0}
        ),
        "entry_count": int(session.get("entry_count", 0)),
        "exit_count": int(session.get("exit_count", 0)),
        "avg_speed_kmh": float(session.get("avg_speed_kmh", 0.0)),
        "max_speed_kmh": float(session.get("max_speed_kmh", 0.0)),
        "speed_calibrated": bool(session.get("speed_calibrated", False)),
        "alerts": session.get("alerts", []),
        "heatmap": session.get("heatmap"),
    }
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO sessions (
                id, source_type, source_name, created_at, model_name, tracker_name,
                confidence_threshold, total_frames, total_detections, unique_tracks,
                average_confidence, category_counts_json, tracks_json, timeline_json,
                download_url, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session["id"],
                session["source_type"],
                session["source_name"],
                session["created_at"],
                session["model_name"],
                session["tracker_name"],
                float(session["confidence_threshold"]),
                int(session["total_frames"]),
                int(session["total_detections"]),
                int(session["unique_tracks"]),
                float(session["average_confidence"]),
                json.dumps(session.get("category_counts", {})),
                json.dumps(session.get("tracks", [])),
                json.dumps(session.get("timeline", [])),
                session.get("download_url"),
                json.dumps(meta),
            ),
        )
        conn.commit()


def list_sessions() -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM sessions ORDER BY created_at DESC"
        ).fetchall()
    return [_row_to_session(r) for r in rows]


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    return _row_to_session(row) if row else None


def delete_session(session_id: str) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        conn.commit()
        return cur.rowcount > 0


def clear_sessions() -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM sessions")
        conn.commit()


def _parse_iso(ts: str) -> Optional[datetime]:
    try:
        cleaned = ts.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _filter_by_period(
    records: List[Dict[str, Any]], period: str
) -> List[Dict[str, Any]]:
    if period not in {"daily", "weekly"}:
        return records
    now = datetime.now(timezone.utc)
    cutoff = now - (timedelta(days=30) if period == "daily" else timedelta(days=84))
    filtered = []
    for rec in records:
        dt = _parse_iso(str(rec.get("created_at", "")))
        if dt is None or dt >= cutoff:
            filtered.append(rec)
    return filtered


def compute_analytics(
    session_id: Optional[str] = None, period: str = "all"
) -> Dict[str, Any]:
    if session_id:
        single = get_session(session_id)
        records = [single] if single else []
    else:
        records = _filter_by_period(list_sessions(), period)

    total_detected = 0
    total_frames = 0
    total_tracks = 0
    total_people_unique = 0
    total_vehicles_unique = 0
    total_entries = 0
    total_exits = 0
    total_alerts = 0
    speed_sum = 0.0
    speed_cnt = 0
    max_speed = 0.0
    weighted_conf_sum = 0.0
    category_totals: Dict[str, int] = {}

    agg_hm_cols = 24
    agg_hm_rows = 16
    agg_hm_cells = [0] * (agg_hm_cols * agg_hm_rows)
    agg_hm_max = 0

    bucket_map: Dict[str, Dict[str, Any]] = {}

    for rec in records:
        dets = int(rec["total_detections"])
        total_detected += dets
        total_frames += int(rec["total_frames"])
        total_tracks += int(rec["unique_tracks"])
        total_people_unique += int(rec.get("people_total_unique") or 0)
        total_vehicles_unique += int(rec.get("vehicle_total_unique") or 0)
        total_entries += int(rec.get("entry_count") or 0)
        total_exits += int(rec.get("exit_count") or 0)
        total_alerts += len(rec.get("alerts") or [])
        avg_sp = float(rec.get("avg_speed_kmh") or 0.0)
        mx_sp = float(rec.get("max_speed_kmh") or 0.0)
        if avg_sp > 0:
            speed_sum += avg_sp
            speed_cnt += 1
        if mx_sp > max_speed:
            max_speed = mx_sp

        weighted_conf_sum += float(rec["average_confidence"]) * max(dets, 1)
        cats = rec.get("category_counts", {})
        for cat, cnt in cats.items():
            category_totals[cat] = category_totals.get(cat, 0) + int(cnt)

        hm = rec.get("heatmap")
        if (
            isinstance(hm, dict)
            and hm.get("cols") == agg_hm_cols
            and hm.get("rows") == agg_hm_rows
            and isinstance(hm.get("cells"), list)
            and len(hm["cells"]) == agg_hm_cols * agg_hm_rows
        ):
            for idx, val in enumerate(hm["cells"]):
                agg_hm_cells[idx] += int(val or 0)
                if agg_hm_cells[idx] > agg_hm_max:
                    agg_hm_max = agg_hm_cells[idx]

        # Build Daily / Weekly period bucket
        dt = _parse_iso(str(rec.get("created_at", "")))
        if dt is None:
            dt = datetime.now(timezone.utc)
        if period == "weekly":
            iso_year, iso_week, _ = dt.isocalendar()
            b_key = f"{iso_year}-W{iso_week:02d}"
            b_label = f"Week {iso_week} ({dt.strftime('%b %d')})"
        else:
            b_key = dt.strftime("%Y-%m-%d")
            b_label = dt.strftime("%b %d, %Y")

        if b_key not in bucket_map:
            bucket_map[b_key] = {
                "period_label": b_label,
                "date_key": b_key,
                "sessions": 0,
                "total_detections": 0,
                "people": 0,
                "vehicles": 0,
                "cars": 0,
                "bikes": 0,
                "buses": 0,
                "trucks": 0,
                "animals": 0,
                "entries": 0,
                "exits": 0,
                "_conf_sum": 0.0,
            }
        b = bucket_map[b_key]
        cars_c = int(cats.get("car", 0))
        bikes_c = int(cats.get("bike", 0))
        buses_c = int(cats.get("bus", 0))
        trucks_c = int(cats.get("truck", 0))
        b["sessions"] += 1
        b["total_detections"] += dets
        b["people"] += int(cats.get("person", 0))
        b["cars"] += cars_c
        b["bikes"] += bikes_c
        b["buses"] += buses_c
        b["trucks"] += trucks_c
        b["vehicles"] += cars_c + bikes_c + buses_c + trucks_c
        b["animals"] += int(cats.get("animal", 0))
        b["entries"] += int(rec.get("entry_count") or 0)
        b["exits"] += int(rec.get("exit_count") or 0)
        b["_conf_sum"] += float(rec["average_confidence"])

    avg_conf = (
        weighted_conf_sum / total_detected
        if total_detected > 0
        else (
            sum(float(r["average_confidence"]) for r in records) / len(records)
            if records
            else 0.0
        )
    )

    total_people = category_totals.get("person", 0)
    vehicle_breakdown = {
        "car": category_totals.get("car", 0),
        "bike": category_totals.get("bike", 0),
        "bus": category_totals.get("bus", 0),
        "truck": category_totals.get("truck", 0),
    }
    total_vehicles = sum(vehicle_breakdown.values())
    total_animals = category_totals.get("animal", 0)

    category_distribution = [
        {
            "category": cat,
            "label": CATEGORY_DISPLAY.get(cat, cat.title()),
            "count": cnt,
        }
        for cat, cnt in sorted(category_totals.items(), key=lambda kv: kv[1], reverse=True)
        if cnt > 0
    ]

    detection_timeline: List[Dict[str, Any]] = []
    object_counting_series: List[Dict[str, Any]] = []

    if len(records) == 1 and records[0].get("timeline"):
        rec = records[0]
        for idx, pt in enumerate(rec["timeline"]):
            label = f"F{pt.get('frame', idx + 1)}"
            detection_timeline.append(
                {
                    "label": label,
                    "timestamp": rec["created_at"],
                    "total": int(pt.get("total", 0)),
                    "people": int(pt.get("people", 0)),
                    "vehicles": int(pt.get("vehicles", 0)),
                    "animals": int(pt.get("animals", 0)),
                    "avg_confidence": float(rec["average_confidence"]),
                }
            )
            object_counting_series.append(
                {
                    "step": label,
                    "people": int(pt.get("people", 0)),
                    "cars": int(pt.get("cars", pt.get("vehicles", 0))),
                    "bikes": int(pt.get("bikes", 0)),
                    "buses": int(pt.get("buses", 0)),
                    "trucks": int(pt.get("trucks", 0)),
                    "animals": int(pt.get("animals", 0)),
                }
            )
    else:
        for idx, rec in enumerate(reversed(records)):
            short_label = f"S{idx + 1}"
            cats = rec.get("category_counts", {})
            veh = (
                int(cats.get("car", 0))
                + int(cats.get("bike", 0))
                + int(cats.get("bus", 0))
                + int(cats.get("truck", 0))
            )
            detection_timeline.append(
                {
                    "label": short_label,
                    "timestamp": rec["created_at"],
                    "total": int(rec["total_detections"]),
                    "people": int(cats.get("person", 0)),
                    "vehicles": veh,
                    "animals": int(cats.get("animal", 0)),
                    "avg_confidence": float(rec["average_confidence"]),
                }
            )
            object_counting_series.append(
                {
                    "step": short_label,
                    "people": int(cats.get("person", 0)),
                    "cars": int(cats.get("car", 0)),
                    "bikes": int(cats.get("bike", 0)),
                    "buses": int(cats.get("bus", 0)),
                    "trucks": int(cats.get("truck", 0)),
                    "animals": int(cats.get("animal", 0)),
                }
            )

    period_summary = []
    for k in sorted(bucket_map.keys()):
        b = bucket_map[k]
        sess_n = max(1, b["sessions"])
        period_summary.append(
            {
                "period_label": b["period_label"],
                "date_key": b["date_key"],
                "sessions": b["sessions"],
                "total_detections": b["total_detections"],
                "people": b["people"],
                "vehicles": b["vehicles"],
                "cars": b["cars"],
                "bikes": b["bikes"],
                "buses": b["buses"],
                "trucks": b["trucks"],
                "animals": b["animals"],
                "entries": b["entries"],
                "exits": b["exits"],
                "avg_confidence": round(b["_conf_sum"] / sess_n, 4),
            }
        )

    return {
        "period": period,
        "total_sessions": len(records),
        "total_detected_objects": total_detected,
        "total_people": total_people,
        "total_people_unique": total_people_unique,
        "total_vehicles": total_vehicles,
        "total_vehicles_unique": total_vehicles_unique,
        "vehicle_breakdown": vehicle_breakdown,
        "total_animals": total_animals,
        "total_entries": total_entries,
        "total_exits": total_exits,
        "total_alerts": total_alerts,
        "avg_speed_kmh": round(speed_sum / speed_cnt, 1) if speed_cnt > 0 else 0.0,
        "max_speed_kmh": round(max_speed, 1),
        "active_tracking_ids": total_tracks,
        "average_confidence": round(avg_conf, 4),
        "processed_frames": total_frames,
        "category_distribution": category_distribution,
        "detection_timeline": detection_timeline,
        "object_counting_series": object_counting_series,
        "period_summary": period_summary,
        "aggregated_heatmap": {
            "cols": agg_hm_cols,
            "rows": agg_hm_rows,
            "cells": agg_hm_cells,
            "max_value": agg_hm_max,
        }
        if agg_hm_max > 0
        else None,
    }


def generate_csv_report(
    session_id: Optional[str] = None, period: str = "all"
) -> str:
    summary = compute_analytics(session_id=session_id, period=period)
    records = (
        [get_session(session_id)]
        if session_id and get_session(session_id)
        else _filter_by_period(list_sessions(), period)
    )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["AI OBJECT DETECTION & REAL-TIME TRACKING SYSTEM - ANALYTICS REPORT"])
    writer.writerow(["Period", period.upper()])
    writer.writerow(["Total Sessions", summary["total_sessions"]])
    writer.writerow(["Total Detections", summary["total_detected_objects"]])
    writer.writerow(["People Detections", summary["total_people"]])
    writer.writerow(["Unique People", summary["total_people_unique"]])
    writer.writerow(["Vehicle Detections", summary["total_vehicles"]])
    writer.writerow(["Unique Vehicles", summary["total_vehicles_unique"]])
    writer.writerow(["Entries", summary["total_entries"]])
    writer.writerow(["Exits", summary["total_exits"]])
    writer.writerow(["Average Confidence (%)", round(summary["average_confidence"] * 100, 2)])
    writer.writerow([])
    writer.writerow(
        [
            "Session ID",
            "Created At",
            "Source Type",
            "Source Name",
            "Model",
            "Tracker",
            "Frames",
            "Detections",
            "Unique Tracks",
            "Entries",
            "Exits",
            "Avg Confidence (%)",
            "Max Speed (km/h)",
        ]
    )
    for rec in records:
        if not rec:
            continue
        writer.writerow(
            [
                rec["id"],
                rec["created_at"],
                rec["source_type"],
                rec["source_name"],
                rec["model_name"],
                rec["tracker_name"],
                rec["total_frames"],
                rec["total_detections"],
                rec["unique_tracks"],
                rec.get("entry_count", 0),
                rec.get("exit_count", 0),
                round(float(rec["average_confidence"]) * 100, 2),
                rec.get("max_speed_kmh", 0.0),
            ]
        )
    return buf.getvalue()

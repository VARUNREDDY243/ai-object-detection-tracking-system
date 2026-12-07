# AI Object Detection & Real-Time Tracking System

A futuristic 3D computer vision laboratory web application powered by **React, TypeScript, Tailwind CSS, Three.js, React Three Fiber, Drei, Framer Motion, Recharts**, and a **Python FastAPI** backend running **Ultralytics YOLO11n / YOLOv8**, **OpenCV**, and **BoT-SORT / ByteTrack** multi-object tracking.

---

## Key Features

1. **3D Home Dashboard (`HomeDashboard`)**
   - Interactive Three.js / React Three Fiber laboratory featuring a composite 3D AI scanning sphere, articulated 8-part 3D surveillance camera rig, glowing neural network constellation, rotating digital radar grid, and floating spatial particles.
   - Real-time backend telemetry counters (no hardcoded or simulated data).
2. **3D Live Camera Detection (`LiveDetectionPage`)**
   - Full dual-camera support: Front Camera (`facingMode: "user"`), Back Camera (`facingMode: "environment"`), one-click **Switch Camera**, and enumerated `deviceId` camera selector via `navigator.mediaDevices.enumerateDevices()`.
   - Continuous HTML Canvas JPEG frame capture posted via `FormData` to `POST /detect` (FastAPI YOLO11n + BoT-SORT) or processed directly on-device via TensorFlow.js COCO-SSD when FastAPI is not connected.
   - Holographic 3D scanning frame with animated scanner sweep, synchronized bounding boxes, class names, confidence percentages, unique tracking IDs, and live analytics counters.
3. **3D Video Upload Workspace (`VideoUploadPage`)**
   - Drag-and-drop MP4, AVI, and MOV upload with instant video preview.
   - Frame-by-frame OpenCV + YOLO11 / YOLOv8 + BoT-SORT / ByteTrack processing with an animated 3D holographic tensor processing indicator (`ProcessingCore3D`).
   - Annotated output playback and direct processed video download.
4. **3D Digital Object Tracking Arena (`ObjectTrackingPage`)**
   - Interactive 3D tracking arena mapping real backend tracking IDs (`person`, `car`, `bike`, `bus`, `truck`, `animal`) into 3D ground-plane space with category-specific composite 3D models, glowing movement trajectories, camera angle presets, and target inspector.
5. **Analytics Dashboard (`AnalyticsPage`)**
   - 3D perspective tilt KPI cards and Recharts visualizations (Category Distribution bar & donut charts, Detection Timeline area chart, Multi-class Object Counting line graph) driven strictly by persisted session data.
6. **Detection History (`DetectionHistoryPage`)**
   - Searchable and filterable list of persisted webcam and video detection sessions with category statistics, 3D arena inspection, processed video download, individual delete, and clear history.
7. **System Settings (`SettingsPage`)**
   - Configurable FastAPI backend URL, YOLO11 & YOLOv8 model weights (`yolo11n.pt`–`yolo11x.pt`, `yolov8n.pt`–`yolov8x.pt`), tracker selection (`BoT-SORT` / `ByteTrack`), confidence threshold, live frame rate, overlay toggles, camera selection, and 3D lighting accent palette.

---

## Project Structure

```text
├── index.html
├── package.json
├── .env.example
├── src/
│   ├── App.tsx
│   ├── index.css
│   ├── types/vision.ts
│   ├── services/api.ts
│   ├── context/VisionContext.tsx
│   ├── utils/webgl.ts
│   ├── components/
│   │   ├── layout/Sidebar.tsx
│   │   ├── ui/BackendSetupModal.tsx
│   │   ├── ui/TiltCard3D.tsx
│   │   └── three/
│   │       ├── StudioEnvironment.tsx
│   │       ├── HeroVisionScene.tsx
│   │       ├── ProcessingCore3D.tsx
│   │       └── TrackingArena3D.tsx
│   └── pages/
│       ├── HomeDashboard.tsx
│       ├── LiveDetectionPage.tsx
│       ├── VideoUploadPage.tsx
│       ├── ObjectTrackingPage.tsx
│       ├── AnalyticsPage.tsx
│       ├── DetectionHistoryPage.tsx
│       └── SettingsPage.tsx
└── backend/
    ├── requirements.txt
    ├── main.py
    ├── tracker.py
    ├── video_processor.py
    ├── database.py
    └── schemas.py
```

---

## Installation & Setup

### 1. Frontend Setup (Node.js 18+)

```bash
npm install
cp .env.example .env
npm run dev
```

The frontend runs on `http://localhost:3000`.

### 2. Python FastAPI Backend Setup (Python 3.10+)

```bash
cd backend
python -m venv venv

# Activate virtual environment:
# macOS / Linux:
source venv/bin/activate
# Windows PowerShell:
# .\venv\Scripts\Activate.ps1

pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

> **Note**: On the first inference run, Ultralytics automatically downloads the selected pretrained YOLO11 weight file (default `yolo11n.pt`). Interactive Swagger API documentation is automatically available at `http://localhost:8000/docs`.

---

## API Documentation

### REST Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns backend status, active YOLO model, tracker, compute device (CUDA/MPS/CPU), and OpenCV/Ultralytics versions. |
| `GET` | `/api/settings` | Returns current server-side inference configuration. |
| `PUT` | `/api/settings` | Updates default YOLO model (`yolo11n.pt`), tracker algorithm (`botsort` / `bytetrack`), confidence threshold, and target FPS. |
| `POST` | `/detect` | Accepts multipart `FormData` (`file` JPEG frame, `session_id`, `model`, `tracker`, `confidence`, `source_name`), runs pretrained YOLO11n + BoT-SORT tracking, and returns bounding boxes, labels, confidence percentages, unique tracking IDs, and live analytics counts. |
| `POST` | `/api/detect/frame` | Runs single-frame YOLO11 / YOLOv8 detection and persistent tracking on a base64-encoded image frame. |
| `POST` | `/api/sessions/{session_id}/finalize` | Finalizes an active webcam tracking session and persists its statistics and trajectories to SQLite. |
| `POST` | `/api/video/upload` | Accepts multipart MP4/AVI/MOV video upload (`file`, `model`, `tracker`, `confidence`) and starts background frame-by-frame processing. |
| `GET` | `/api/video/status/{job_id}` | Returns live video processing status, frame progress (`0–100%`), detection counts, and completed tracks. |
| `GET` | `/api/video/download/{job_id}` | Streams or downloads the annotated MP4 output video with bounding boxes, labels, and tracking IDs. |
| `GET` | `/api/analytics` | Computes real aggregate KPIs, category distribution, detection timeline, and object counting series (optionally filtered by `?session_id=`). |
| `GET` | `/api/sessions` | Lists all stored detection sessions ordered by newest first. |
| `GET` | `/api/sessions/{session_id}` | Fetches full session metadata, category counts, timeline, and tracked object trajectories. |
| `DELETE` | `/api/sessions/{session_id}` | Deletes a single detection session from SQLite. |
| `DELETE` | `/api/sessions` | Clears all stored detection history. |

### WebSocket Endpoint

- **`WS /ws/detect`**
  - Client sends `{ "type": "config", "model": "yolo11n.pt", "tracker": "botsort", "confidence": 0.35, "source_name": "Live Webcam Stream" }` to initialize a persistent session.
  - Client streams frames `{ "type": "frame", "image_base64": "<jpeg_base64>", "confidence": 0.35 }`.
  - Server responds with `{ "type": "detection", "data": { session_id, frame_index, inference_ms, fps, detections, active_tracks, category_counts, class_counts, people_count, vehicle_count, average_confidence, unique_track_count } }`.
  - Client sends `{ "type": "finalize" }` (or disconnects) to persist the completed session to SQLite.

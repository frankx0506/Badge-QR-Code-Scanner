# Badge Scanner

Offline badge + QR scanner for an Intel RealSense D435i, built to identify conference
attendees as they approach a robot. Finds badges, reads the QR code, tracks people in 3-D
from depth, reads the printed name, company and role on the badge, and runs fully offline (no internet required).

## Features

- **Badge detection** with a trained YOLO model, filtered by real-world size using depth
  (rejects posters, screens, and far-away look-alikes).
- **QR reading** via a fast zxing cascade, a model-based deep decoder for small/blurry codes,
  depth-aided burst super-resolution, and a joint multi-frame decoder for still badges at longer range.
- **Name reading**: the attendee's printed name is read off the badge with offline OCR
  (PP-OCR via RapidOCR, in a background thread) and confirmed over several reads. Names stay
  readable further away than the QR code (~1 m).
- **Company and role**: the company printed under the name, and the role (a job title if printed,
  otherwise the badge type such as Exhibitor or Attendee), also confirmed over several reads.
  Shown on the person's box and saved in the visitor list.
- **Person tracking** in 3-D with a Kalman filter (approach states, badge-to-person assignment,
  QR as identity, occlusion handling, re-identification after leaving the view, scan-priority
  ordering). Can track in fixed room coordinates when the robot sends its camera pose.
- **Visitor list**: counts each person who comes up to be scanned once (within 1.5 m), combining
  QR code, printed name, body re-identification and face matching; tolerant of OCR misreads and
  similar names. Saved to `dataset/visitors.json`; "Clear list" on the page starts over.
- **Face matching**: recognises a returning visitor (code and name shown on their box without the
  badge in view) and notices a different person stepping into someone's tracked spot. The badge
  always has the final word. Face fingerprints (numbers, never pictures) are stored in
  `dataset/faces.json`; switching Faces off or "Clear list" deletes them. `--no-faces` turns it
  off, `--no-remember-faces` keeps them in memory only, `--forget-faces-days N` expires them.
- **Wrist camera**: auto-level from the D435i accelerometer (or the robot's roll via
  `POST /api/roll`), a robot-finger mask, and a second look at tilted badges.
- **Auto-exposure** tuned for the badge (not the room), with 90 fps motion-aware blur control.
- **Modes**: Badge → QR, QR-only, and Other objects (read QR codes on boxes, signs, phones).
- **Local web UI** for the live view, results, people, camera controls and auto-tune.

## Run

```bash
python app.py                 # live D435i, opens http://localhost:8000
python web_ui.py --replay DIR # replay saved photos instead of the camera
```

Requires Python 3, OpenCV, pyrealsense2, numpy (scipy + reedsolo for the deep decoder,
rapidocr + onnxruntime for name reading; the OCR models are in `models/ocr/`).
`--no-names` turns name reading off; `--live-codes` shows a code only right after a real read.
The OCR uses an NVIDIA GPU automatically when the driver and CUDA libraries are available.

## Layout

- `app.py`, `web_ui.py`, `web_ui.html` — application and local web UI
- `badge_detector.py`, `badge_filter.py`, `badge_scanner.py`, `badge_tracker.py` — badge pipeline
- `qr_reader.py`, `qr_soft.py`, `qr_depth.py`, `qr_burst.py`, `qr_struct.py`, `free_qr.py`, `object_qr.py` — QR decoding
- `name_reader.py` — badge name OCR
- `person_tracker.py`, `reid.py`, `face_id.py`, `visitors.py` — people, re-identification, faces, visitor list
- `level.py`, `tilt.py`, `hand_zone.py` — wrist camera: auto-level, tilted badges, robot fingers
- `motion90.py`, `auto_tune.py` — motion and exposure
- `udev/` — permission rule for the camera's motion sensor (auto-level)
- `models/` — badge model, person detector, OCR, face and re-identification models (ONNX)

## Third-party models

- Badge and person detectors: Ultralytics YOLO26 (AGPL-3.0).
- OCR: PP-OCRv6 from PaddleOCR (Apache-2.0).
- Face detection: YuNet (MIT); face recognition: SFace (Apache-2.0), both from the OpenCV model zoo.
- Re-identification: OSNet x0.25 (torchreid, MIT); its weights were trained on the MSMT17 dataset,
  which is licensed for non-commercial research.

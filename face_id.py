"""Face fingerprints: recognise a returning visitor by face, and catch a different person stepping into
someone's tracked spot. Offline: YuNet finds faces (models/face/face_detection_yunet_2023mar.onnx, MIT),
SFace turns a face into 128 numbers (models/face/face_recognition_sface_2021dec.onnx, Apache-2.0).

Privacy: only these numbers are kept, never a face picture, only in memory (never written to disk), and
they are forgotten with "Clear list", when face matching is switched off, or when the app closes.

Only good views are used (whole face inside the frame with a margin, roughly frontal, >= 60 px wide): a
face cut off at the frame edge (forehead outside the picture), turned away or tiny gives fingerprints that
don't match the person's real face. A person's face TEMPLATE is the average of several good views - single
views are too noisy to decide on.
Templates of the same person score high, different people low:
>= SAME (0.50) = the same person, <= DIFFERENT (0.25) = someone else, between = undecided.

    svc = FaceService(FaceID.load())       # background thread
    for serial, emb in svc.step(frame, [(serial, box), ...]):  # results from the previous frames
        ...
"""
import json
import os
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DET = os.path.join(HERE, "models", "face", "face_detection_yunet_2023mar.onnx")
REC = os.path.join(HERE, "models", "face", "face_recognition_sface_2021dec.onnx")
SAME, DIFFERENT = 0.50, 0.25
MIN_VIEWS = 3                    # views in a template before it is used to decide anything


class FaceID:
    def __init__(self, det=DET, rec=REC, width=960, min_px=60, score=0.7):
        self.det = cv2.FaceDetectorYN.create(det, "", (320, 320), score, 0.3, 50)
        self.rec = cv2.FaceRecognizerSF.create(rec, "")
        self.width, self.min_px = width, min_px

    @classmethod
    def load(cls):
        if not (os.path.exists(DET) and os.path.exists(REC)):
            return None
        try:
            return cls()
        except Exception as e:
            print("face matching off:", e)
            return None

    def good(self, r, W, H):
        """A face we can trust a fingerprint from: inside the frame, big enough, facing the camera."""
        x, y, w, h = r[:4]
        # clear of the frame edge by a margin: a face cut off at the edge (forehead outside the picture -
        # common with the camera low on the wrist) still gets a box, but its fingerprint is not that person's
        m = max(4.0, 0.08 * h)
        if w < self.min_px or x < m or y < m or x + w > W - m or y + h > H - m:
            return False
        le, re_, nose = r[4:6], r[6:8], r[8:10]
        eye = float(np.linalg.norm(re_ - le))
        if eye < 0.25 * w:
            return False                                   # turned sideways
        return abs(nose[0] - (le[0] + re_[0]) / 2) < 0.25 * eye

    def faces(self, frame):
        """[(face_row 15 numbers in frame pixels)] of the good faces in the frame."""
        H, W = frame.shape[:2]
        s = min(1.0, self.width / W)
        small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, F = self.det.detect(small)
        out = []
        for r in ([] if F is None else F):
            r = r.copy()
            r[:14] /= s
            if self.good(r, W, H):
                out.append(r)
        return out

    def embed(self, frame, r):
        e = self.rec.feature(self.rec.alignCrop(frame, r)).reshape(-1).astype(np.float32)
        return e / (np.linalg.norm(e) + 1e-9)

    def for_people(self, frame, people):
        """people: [(key, (x1, y1, x2, y2))]. -> [(key, fingerprint)] for people whose face is clearly
        theirs: the face centre lies in the top part of exactly one person's box (else it is skipped)."""
        out = []
        faces = self.faces(frame)
        for r in faces:
            cx, cy = r[0] + r[2] / 2, r[1] + r[3] / 2
            owners = [k for k, (x1, y1, x2, y2) in people
                      if x1 <= cx <= x2 and y1 - 0.1 * (y2 - y1) <= cy <= y1 + 0.5 * (y2 - y1)]
            if len(owners) == 1:
                out.append((owners[0], self.embed(frame, r)))
        return out


class FaceTemplate:
    """Average of a person's good face views (unit vector), plus the last few views to notice a change."""

    def __init__(self, cap=8):
        self.sum, self.n, self.cap, self.recent = None, 0, cap, []

    @property
    def vec(self):
        if self.sum is None:
            return None
        return self.sum / (np.linalg.norm(self.sum) + 1e-9)

    @property
    def ready(self):
        return self.n >= MIN_VIEWS

    def recent_vec(self, k=MIN_VIEWS):
        if len(self.recent) < k:
            return None
        m = np.sum(self.recent[-k:], axis=0)
        return m / (np.linalg.norm(m) + 1e-9)

    def add(self, e, learn=True):
        """A new view. learn=False: only noted as recent (it doesn't agree with the template)."""
        self.recent = (self.recent + [e])[-MIN_VIEWS:]
        if not learn:
            return
        if self.sum is None:
            self.sum, self.n = e.copy(), 1
        elif self.n < self.cap:
            self.sum, self.n = self.sum + e, self.n + 1
        else:                                             # full: a slow running average (lighting, glasses)
            self.sum, self.n = self.sum * (self.cap - 1) / self.cap + e, self.cap

    def sim(self, other):
        """Similarity of two ready templates, or None."""
        if other is None or not self.ready or not other.ready:
            return None
        return float(self.vec @ other.vec)


def face_sim(a, b):
    return a.sim(b) if a is not None else None


class FaceService:
    """Runs FaceID in a background thread on the newest frame; the camera loop never waits for it."""

    def __init__(self, fid, min_period=0.1):
        self.fid, self.min_period = fid, min_period
        self.enabled = True
        self._job, self._results = None, []
        self._cv = threading.Condition()
        self._last = 0.0
        self.ms = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def step(self, frame, people, now=None):
        """Hand over this frame (if the worker is free) and return finished [(key, fingerprint)]."""
        now = time.time() if now is None else now
        with self._cv:
            out, self._results = self._results, []
            if self.enabled and people and self._job is None and now - self._last >= self.min_period:
                self._job, self._last = (frame.copy(), list(people)), now   # (the loop draws on its frame)
                self._cv.notify()
        return out if self.enabled else []

    def _loop(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._job is not None)
                frame, people = self._job
            t = time.perf_counter()
            try:
                res = self.fid.for_people(frame, people)
            except Exception as e:
                print("face matching error:", e, flush=True)
                res = []
            self.ms = 0.8 * self.ms + 0.2 * (time.perf_counter() - t) * 1000
            with self._cv:
                self._results += res
                self._job = None


class FaceStore:
    """Faces remembered across restarts, in their own file (dataset/faces.json - never uploaded):
    per badge code: face template + printed name, company, role + last seen; per visitor id: face template.
    forget_days > 0: entries not seen for that many days are dropped when loading / saving.
    clear() deletes the file (Clear list, or face matching switched off)."""

    def __init__(self, path, forget_days=0):
        self.path, self.forget_days = path, forget_days
        self._lock = threading.Lock()
        self._gen, self._sig = 0, None

    def _fresh(self, last, now):
        return not self.forget_days or now - (last or now) <= self.forget_days * 86400

    @staticmethod
    def _pack(f):
        return {"sum": [round(float(x), 6) for x in f.sum], "n": int(f.n)}

    @staticmethod
    def _unpack(d):
        f = FaceTemplate()
        f.sum, f.n = np.asarray(d["sum"], np.float32), int(d["n"])
        return f

    def save(self, tracker, registry=None):
        now = time.time()
        with self._lock:
            gen = self._gen
        codes = {}
        for code, f in list(tracker.faces.items()):
            if f.sum is None:
                continue
            last = tracker.seen.get(code) or getattr(f, "last", None) or now
            if self._fresh(last, now):
                codes[code] = dict(self._pack(f), name=tracker.names.get(code), last=last,
                                   **(getattr(tracker, "details", {}).get(code) or {}))
        vis = {}
        if registry is not None:
            for v in list(registry.live()):
                if v.face is not None and v.face.sum is not None and self._fresh(v.last_seen, now):
                    vis[v.vid] = dict(self._pack(v.face), last=v.last_seen)
        sig = (tuple(sorted((k, d["n"], round(d["sum"][0], 4), d.get("company"), d.get("role")) for k, d in codes.items())),
               tuple(sorted((k, d["n"], round(d["sum"][0], 4)) for k, d in vis.items())))
        if sig == self._sig or (not codes and not vis and not os.path.exists(self.path)):
            return                                        # nothing new (or nothing at all) to write
        tmp = f"{self.path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with self._lock:
            if gen != self._gen:
                return                                    # cleared meanwhile: don't bring them back
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # readable by this user only
            with os.fdopen(fd, "w") as fh:
                json.dump({"saved": now, "codes": codes, "visitors": vis}, fh)
            os.replace(tmp, self.path)
            self._sig = sig

    def load(self, tracker, registry=None):
        """Put the remembered faces back. Returns how many were loaded."""
        if not self.path or not os.path.exists(self.path):
            return 0
        try:
            data = json.load(open(self.path))
        except Exception as e:
            print("remembered faces unreadable, starting without them:", e)
            return 0
        now, n = time.time(), 0
        for code, d in (data.get("codes") or {}).items():
            if not self._fresh(d.get("last"), now):
                continue
            f = self._unpack(d)
            f.last = d.get("last")
            tracker.faces[code] = f
            if d.get("name") and code not in tracker.names:
                tracker.names[code] = d["name"]
            if (d.get("company") or d.get("role")) and code not in tracker.details:
                tracker.details[code] = {"company": d.get("company"), "role": d.get("role")}
            n += 1
        if registry is not None:
            by = {v.vid: v for v in registry.visitors}
            for vid, d in (data.get("visitors") or {}).items():
                v = registry._root(by.get(vid))
                if v is not None and self._fresh(d.get("last"), now):
                    v.face = self._unpack(d)
                    n += 1
        return n

    def clear(self):
        with self._lock:
            self._gen += 1
            self._sig = None
            try:
                os.remove(self.path)
            except FileNotFoundError:
                pass

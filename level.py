"""Auto-level for a camera on a robot wrist: rotate each frame so people and badges stand upright.

The badge detector expects roughly upright badges and misses them as the camera rolls away from
level. The wrist rolls, so the frame is turned back upright before anything is detected, and
positions are mapped back where the raw camera image is needed (the 90 fps motion meter).

Where the roll angle comes from, first available wins:
  1. the robot: Leveler.set_roll(deg) (e.g. from the wrist joint angle; HTTP POST /api/roll {"deg": x}),
     valid for `override_s` seconds after each update;
  2. the D435i's own accelerometer (gravity direction), read in a background thread (ImuRoll);
  3. none: frames are used as they are.

    lv = Leveler(ImuRoll.open(serial))      # or Leveler(None)
    color, depth = lv.apply(color, depth)   # upright frames (unchanged when the roll is small)
    box_raw = lv.to_raw_box(box)            # a box in the upright frame -> box in the raw camera frame
"""
import math
import threading
import time

import cv2
import numpy as np


class ImuRoll:
    """Camera roll (deg) from the D435i accelerometer: the direction of gravity in the image plane,
    low-pass filtered. 0 = camera level; positive = the image content appears turned clockwise (the
    camera rolled counter-clockwise, seen from behind it). The leveler turns it back by the same angle.
    `sign` flips the convention if a camera reports the axes the other way."""

    def __init__(self, pipe, sign=1.0, alpha=0.15):
        self.pipe, self.sign, self.alpha = pipe, sign, alpha
        self._g = None
        self._lock = threading.Lock()
        self.t = 0.0

    _warned = False

    @classmethod
    def open(cls, serial=None, sign=1.0, device=None):
        """Start the accelerometer (63 Hz) on the camera's motion sensor directly - it works alongside the
        colour/depth pipeline (a second pipeline on the same camera is refused). None if unavailable.
        On Linux the RealSense udev rules must let normal users read the motion sensor (udev/README)."""
        try:
            import pyrealsense2 as rs
            # use the app's own connection to the camera when given: opening a second one while the camera
            # streams can stall it
            devs = [device] if device is not None else \
                [d for d in rs.context().query_devices()
                 if serial is None or d.get_info(rs.camera_info.serial_number) == serial]
            ms = next(s for d in devs for s in d.query_sensors()
                      if s.get_info(rs.camera_info.name) == "Motion Module")
            prof = min((p for p in ms.get_stream_profiles() if p.stream_type() == rs.stream.accel),
                       key=lambda p: p.fps())
            self = cls(ms, sign)
            ms.open(prof)
            ms.start(self._on_frame)
            cls._warned = False
            return self
        except StopIteration:
            msg = "this camera has no motion sensor"
        except Exception as e:
            msg = str(e)
            if "Permission denied" in msg:
                msg = "no permission to read the motion sensor - install the udev rule (udev/README)"
        if not cls._warned:                       # say it once, not on every retry
            print("auto-level: accelerometer unavailable:", msg, flush=True)
            cls._warned = True
        return None

    def _on_frame(self, f):
        try:
            m = f.as_motion_frame()
            if not m:
                return
            d = m.get_motion_data()
            self.feed(d.x, d.y, d.z)
        except Exception:
            pass

    def feed(self, ax, ay, az):
        """One accelerometer sample (m/s^2, camera axes: x right, y down, z forward)."""
        g = np.array([ax, ay, az], float)
        with self._lock:
            self._g = g if self._g is None else (1 - self.alpha) * self._g + self.alpha * g
            self.t = time.time()

    def roll(self):
        """Roll in degrees, or None when there is no recent sample or the camera points straight up/down
        (gravity along the view axis: roll is undefined)."""
        with self._lock:
            g, t = self._g, self.t
        if g is None or time.time() - t > 1.0:
            return None
        gx, gy = g[0], g[1]
        if math.hypot(gx, gy) < 0.35 * np.linalg.norm(g):       # looking almost straight up or down
            return None
        # a level D435i reads gravity as about (0, -9.8, 0); roll = angle of (gx, gy) from that direction
        return self.sign * math.degrees(math.atan2(gx, -gy))

    def close(self):
        for f in (self.pipe.stop, self.pipe.close):          # self.pipe is the motion sensor
            try:
                f()
            except Exception:
                pass


class Leveler:
    def __init__(self, imu=None, min_deg=8.0, off_deg=5.0, hold_s=0.5, override_s=1.0):
        """Frames are turned once the roll reaches min_deg and stop being turned below off_deg (no flicker
        between turned / not turned near the threshold); a missing roll reading keeps the last turn for
        hold_s (e.g. the camera briefly looking straight down)."""
        self.imu, self.min_deg, self.override_s = imu, min_deg, override_s
        self.off_deg, self.hold_s = off_deg, hold_s
        self._last_roll, self._last_roll_t = None, 0.0
        self._override, self._override_t = None, 0.0
        self.enabled = True
        self.M = self.Minv = None
        self.angle = 0.0
        self.source = None

    def set_roll(self, deg):
        """Roll from the robot (degrees, same convention as ImuRoll); None clears it."""
        self._override, self._override_t = (None if deg is None else float(deg)), time.time()

    def current(self):
        if self._override is not None and time.time() - self._override_t <= self.override_s:
            return self._override, "robot"
        r = self.imu.roll() if self.imu is not None else None
        return (r, "camera IMU") if r is not None else (None, None)

    def apply(self, color, depth=None):
        """Upright copies of the frames (or the frames themselves when level enough / no roll known)."""
        roll, src = self.current() if self.enabled else (None, None)
        now = time.time()
        if roll is None and self.enabled and self._last_roll is not None and now - self._last_roll_t <= self.hold_s:
            roll, src = self._last_roll, "held"
        elif roll is not None:
            self._last_roll, self._last_roll_t = roll, now
        self.source = src
        need = self.off_deg if self.M is not None else self.min_deg      # hysteresis
        if roll is None or abs(roll) < need or color is None:
            self.M = self.Minv = None
            self.angle = 0.0 if roll is None else roll
            return color, depth
        H, W = color.shape[:2]
        # turn the image back by the roll (world "down" ends up straight down)
        self.M = cv2.getRotationMatrix2D((W / 2, H / 2), roll, 1.0)
        self.Minv = cv2.invertAffineTransform(self.M)
        self.angle = roll
        up = cv2.warpAffine(color, self.M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        if depth is not None:
            dh, dw = depth.shape[:2]
            Md = self.M if (dh, dw) == (H, W) else cv2.getRotationMatrix2D((dw / 2, dh / 2), roll, 1.0)
            depth = cv2.warpAffine(depth, Md, (dw, dh), flags=cv2.INTER_NEAREST, borderValue=0)
        return up, depth

    def rotate_mask(self, mask):
        """A mask defined on the raw camera image (e.g. the robot fingers) -> the upright frame."""
        if mask is None or self.M is None:
            return mask
        H, W = mask.shape[:2]
        return cv2.warpAffine(mask, self.M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)

    def point_to_raw(self, xyz, intr):
        """A 3-D point (m) measured in the levelled frame -> the same point in the raw camera frame
        (its pixel is turned back; the distance is unchanged)."""
        if self.Minv is None or xyz is None or xyz[2] <= 0:
            return xyz
        x, y, z = (float(v) for v in xyz)
        u, v = x * intr.fx / z + intr.ppx, y * intr.fy / z + intr.ppy
        ur, vr = self.Minv @ np.array([u, v, 1.0])
        return np.array([(ur - intr.ppx) * z / intr.fx, (vr - intr.ppy) * z / intr.fy, z])

    def to_raw_box(self, box):
        """(x1, y1, x2, y2) in the upright frame -> bounding box of it in the raw camera frame."""
        if box is None or self.Minv is None:
            return box
        x1, y1, x2, y2 = box[:4]
        pts = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], float) @ self.Minv.T
        return (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())

"""The robot's own hand in front of a wrist camera: where it is in the image, and what it hides.

models/hand_mask.png marks the pixels covered by the robot's fingers in the raw camera image (white =
hand). With it:
  * detections that are mostly the hand itself (e.g. curled fingers seen as a "person") are ignored;
  * a badge partly behind the fingers is reported with how much is covered and how far it would have
    to move up / sideways in the image to be clear - a hint for the arm to re-aim. (The QR code sits at
    the bottom of the badge, the first part the fingers hide.)

    hz = HandZone.load()                    # None if there is no mask
    hz.update(frame_shape, leveler)         # once per frame (follows the auto-level rotation)
    hz.cover(box) -> 0..1                   # fraction of the box behind the hand
    hz.clear_shift(box) -> (dx, dy) px      # smallest move of the box (in the image) that clears it
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "models", "hand_mask.png")


class HandZone:
    def __init__(self, mask):
        self.raw = (mask > 0).astype(np.uint8) * 255
        self.mask = None                         # in the current (possibly upright) frame
        self._key = None

    @classmethod
    def load(cls, path=DEFAULT):
        if not path or not os.path.exists(path):
            return None
        m = cv2.imread(path, 0)
        return cls(m) if m is not None and m.any() else None

    def update(self, shape, leveler=None):
        H, W = shape[:2]
        # turned mask cached per 3 deg (not re-turned + re-integrated on every 1 deg change)
        angle = 3 * round(leveler.angle / 3) if (leveler is not None and leveler.M is not None) else 0
        if self._key == (H, W, angle):
            return
        m = self.raw if self.raw.shape[:2] == (H, W) else cv2.resize(self.raw, (W, H), interpolation=cv2.INTER_NEAREST)
        if angle and leveler is not None:
            Wc, Hc = m.shape[1], m.shape[0]
            m = cv2.warpAffine(m, cv2.getRotationMatrix2D((Wc / 2, Hc / 2), angle, 1.0), (Wc, Hc),
                               flags=cv2.INTER_NEAREST, borderValue=0)
        self.mask, self._key = m > 0, (H, W, angle)
        self._ii = cv2.integral(self.mask.astype(np.uint8))

    def _sum(self, x1, y1, x2, y2):
        ii = self._ii
        return int(ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1])

    def _clip(self, box):
        H, W = self.mask.shape
        x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
        return max(0, x1), max(0, y1), min(W, x2), min(H, y2)

    def cover(self, box):
        """Fraction of the box (x1, y1, x2, y2) behind the hand."""
        if self.mask is None:
            return 0.0
        x1, y1, x2, y2 = self._clip(box)
        a = (x2 - x1) * (y2 - y1)
        return self._sum(x1, y1, x2, y2) / a if a > 0 else 0.0

    def clear_shift(self, box, max_cover=0.02):
        """Smallest move (dx, dy) in pixels that leaves the box at most max_cover behind the hand: tries
        up, left and right in steps of 4% of the frame; None if no such move within the frame."""
        if self.mask is None or self.cover(box) <= max_cover:
            return (0, 0)
        H, W = self.mask.shape
        x1, y1, x2, y2 = box[:4]
        best = None
        for k in range(1, 26):
            for dx, dy in ((0, -k * 0.04 * H), (-k * 0.04 * W, 0), (k * 0.04 * W, 0)):
                b = (x1 + dx, y1 + dy, x2 + dx, y2 + dy)
                if b[0] < 0 or b[1] < 0 or b[2] > W or b[3] > H:
                    continue
                if self.cover(b) <= max_cover:
                    d = abs(dx) + abs(dy)
                    if best is None or d < best[0]:
                        best = (d, (int(dx), int(dy)))
            if best is not None:
                return best[1]
        return None

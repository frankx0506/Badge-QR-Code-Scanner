"""Tilted badges: look again with the frame turned, only when the normal pass found nothing.

The badge detector expects (near-)upright badges; a badge hanging sideways on its lanyard (or a
camera roll the auto-level can't measure) can be missed. Instead of a rotation-trained model, the
frame is turned by a few fixed angles and the normal pipeline (detector, size check, QR) runs on the
turned frame; what it finds is mapped back to the real frame. Upright detection is untouched.

    res = tilt_process(color, depth, intr, mode, max_dist, detector, order, angle=45)
    # res["badges"] quads (rotated 4-point outlines) and res["qr"] points are in the real frame
"""
import cv2
import numpy as np

from test_ui import process

ANGLES = (45, -45, 90, -90, 180)


def _turn(color, depth, angle):
    H, W = color.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
    c = cv2.warpAffine(color, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    d = None
    if depth is not None:
        dh, dw = depth.shape[:2]
        Md = M if (dh, dw) == (H, W) else cv2.getRotationMatrix2D((dw / 2, dh / 2), angle, 1.0)
        d = cv2.warpAffine(depth, Md, (dw, dh), flags=cv2.INTER_NEAREST, borderValue=0)
    return c, d, cv2.invertAffineTransform(M)


def _back(pts, Minv):
    p = np.asarray(pts, np.float32).reshape(-1, 2)
    return (np.hstack([p, np.ones((len(p), 1), np.float32)]) @ Minv.T).astype(np.float32)


def tilt_process(color, depth, intr, mode, max_dist, detector, order=None, angle=45, qr_budget_ms=None):
    """process() on the frame turned by `angle` degrees; badges / QR mapped back to the real frame."""
    c, d, Minv = _turn(color, depth, angle)
    res = process(c, d, intr, mode, max_dist, detector, None, qr_budget_ms=qr_budget_ms, close=False)
    res["badges"] = [(_back(q, Minv), dist, lmm, smm) for q, dist, lmm, smm in res["badges"]]
    res["rejected"] = [(_back(q, Minv), why) for q, why in res["rejected"]]
    if res["qr"] is not None and res["qr"][1] is not None:
        t, pts, dist = res["qr"]
        res["qr"] = (t, _back(pts, Minv), dist)
    if res.get("qr_try"):
        crop, (x1, y1, x2, y2), dist = res["qr_try"]
        q = _back([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], Minv)
        res["qr_try"] = (crop, (float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())), dist)
    if order is not None and len(res["badges"]) > 1:
        res["badges"].sort(key=lambda b: order((b[0][:, 0].min(), b[0][:, 1].min(), b[0][:, 0].max(), b[0][:, 1].max()), b[1]))
    res["tilt"] = angle
    return res

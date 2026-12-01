"""Person re-identification: a 512-number "fingerprint" of how a person looks (OSNet x0.25, trained on
MSMT17; models/reid/osnet_x0_25.onnx, ~0.9 MB). Two crops of the same person give similar fingerprints
(cosine similarity near 1), different people lower ones - from body shape, clothing patterns and colours,
not just colours, and also when partly visible or close up.

    enc = ReIDEncoder()                       # None-safe: ReIDEncoder.load() returns None without the model
    feats = enc.embed(frame_bgr, boxes)       # [512-d unit vectors], one per (x1, y1, x2, y2) box
    sim = float(feats[0] @ feats[1])          # 1 = same look ... ~0 = unrelated
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "models", "reid", "osnet_x0_25.onnx")
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class ReIDEncoder:
    def __init__(self, path=DEFAULT):
        import onnxruntime as ort
        from badge_detector import _gpu_ok
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = 2, 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        prov = ([("CUDAExecutionProvider", {"use_tf32": "0"})] if _gpu_ok() else []) + ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(path, so, providers=prov)
        self.device = "GPU" if self.sess.get_providers()[0] == "CUDAExecutionProvider" else "CPU"
        self.name = self.sess.get_inputs()[0].name

    @classmethod
    def load(cls, path=DEFAULT):
        if not os.path.exists(path):
            return None
        try:
            return cls(path)
        except Exception as e:
            print("re-identification off:", e)
            return None

    def embed(self, frame, boxes):
        """Unit-length fingerprints for each box (None for boxes too small to use)."""
        if frame is None or not boxes:
            return []
        H, W = frame.shape[:2]
        crops, keep = [], []
        for i, b in enumerate(boxes):
            x1, y1, x2, y2 = (int(v) for v in b[:4])
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            if x2 - x1 < 16 or y2 - y1 < 32:
                continue
            c = cv2.resize(frame[y1:y2, x1:x2], (128, 256), interpolation=cv2.INTER_LINEAR)
            crops.append(((cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1))
            keep.append(i)
        out = [None] * len(boxes)
        if crops:
            f = self.sess.run(None, {self.name: np.stack(crops)})[0]
            f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
            for i, v in zip(keep, f):
                out[i] = v
        return out


def similarity(a, b):
    return None if a is None or b is None else float(a @ b)

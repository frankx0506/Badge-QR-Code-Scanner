"""Person tracking for the badge scanner: who is here, who is coming to the robot, whose badge is whose.

Design:
  * Track PEOPLE (not badges) with a small SORT-style tracker in 3-D: each person's position is the
    depth under the middle of their box, deprojected to metres. Matching uses predicted 3-D distance
    (gate ~0.6 m) plus box overlap, solved as an assignment (Hungarian), ByteTrack-style: confident
    detections first, weak ones only extend existing tracks. Lost tracks are kept for hold_s seconds.
  * The badge is an attribute of the person: a badge belongs to the person whose box contains it at
    the same depth (+-0.35 m); two badges can't go to one person (assignment again).
  * The QR payload is the person's identity (re-identification key). An identity seen within
    regreet_s seconds is marked "returning", so the robot doesn't greet the same visitor twice.
  * Approach states from the depth trajectory:
        FAR          > far_m away
        PRESENT      in range, not coming closer
        APPROACHING  moving toward the robot (radial speed < -0.2 m/s)
        ENGAGED      within engage_m and nearly still for 1 s (standing at the robot)
        IDENTIFIED   badge read and confirmed
        LEAVING      identified/engaged person moving away
  * Appearance: each person also carries their look (running average). A detection that looks clearly
    different (shirt/trousers colours apart, or a different height) can't
    take over a remembered person, even at the same spot - someone stepping into the place another
    person just left starts a NEW track instead of inheriting their name and code.
  * Look = shirt colours, trouser colours (when visible) and height (top of the head, from depth). Two
    people only get confused when all three match.
  * Re-check after a gap: a person missing for more than reverify_s (or who left at the frame edge)
    and then matched again keeps the track, but the name and code are hidden ("pending") until the badge
    is read again. Reading the same code restores them at once.
  * The badge is the final word: a confirmed printed name that doesn't match the name known for the
    person's code drops that code immediately.
    People who leave at the left/right edge are forgotten after exit_hold_s instead of hold_s.
  * Display ids are given only to confirmed people (min_hits), so they count up without gaps.
  * priority() orders people for scanning: unidentified first, ENGAGED > APPROACHING > PRESENT > FAR,
    nearer first. The app reads QR codes, meters exposure and feeds the slow decoder in this order.
"""

import math
import time

import cv2
import numpy as np

from face_id import FaceTemplate, SAME as FACE_SAME, DIFFERENT as FACE_DIFFERENT

try:
    from scipy.optimize import linear_sum_assignment
except Exception:                                   # tiny greedy fallback if scipy is missing
    linear_sum_assignment = None

STATE_RANK = {"ENGAGED": 0, "APPROACHING": 1, "PRESENT": 2, "FAR": 3, "LEAVING": 4, "IDENTIFIED": 5}


def _assign(cost, max_cost):
    """Min-cost matching; pairs with cost >= max_cost are dropped."""
    if cost.size == 0:
        return []
    if linear_sum_assignment is not None:
        r, c = linear_sum_assignment(np.minimum(cost, max_cost + 1))
        return [(i, j) for i, j in zip(r, c) if cost[i, j] < max_cost]
    pairs, used_r, used_c = [], set(), set()
    for k in np.argsort(cost, axis=None):
        i, j = divmod(int(k), cost.shape[1])
        if cost[i, j] >= max_cost:
            break
        if i not in used_r and j not in used_c:
            pairs.append((i, j))
            used_r.add(i)
            used_c.add(j)
    return pairs


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
    return ix / u if u > 0 else 0.0


def _join_split(dets, depth_mm, intr, dz_max=0.25, max_w_m=0.8):
    """One person seen as two boxes side by side (e.g. camera at desk height, the hanging badge
    splitting the torso / legs into a left and a right box): boxes next to each other, at the same
    distance, lined up vertically, and together no wider than one person -> joined into one box.
    Two people side by side are wider than max_w_m together and stay apart."""
    if depth_mm is None or intr is None or len(dets) < 2:
        return dets
    def z_of(d):
        H, W = depth_mm.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in d[:4])
        p = depth_mm[max(0, y1 + (y2 - y1) // 4):min(H, y2 - (y2 - y1) // 4), max(0, x1):min(W, x2)]
        v = p[(p > 150) & (p < 9000)]
        return float(np.median(v)) / 1000 if v.size > 30 else None
    dets = sorted(dets, key=lambda d: d[0])
    out, i = [], 0
    while i < len(dets):
        a = dets[i]
        if i + 1 < len(dets):
            b = dets[i + 1]
            za, zb = z_of(a), z_of(b)
            gap = b[0] - a[2]
            ha, hb = a[3] - a[1], b[3] - b[1]
            ov_y = max(0.0, min(a[3], b[3]) - max(a[1], b[1])) / max(min(ha, hb), 1.0)
            if za and zb and abs(za - zb) <= dz_max and ov_y >= 0.6 and gap <= 0.5 * max(a[2] - a[0], b[2] - b[0]):
                w_m = (max(a[2], b[2]) - min(a[0], b[0])) * min(za, zb) / intr.fx
                if w_m <= max_w_m:
                    out.append((min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4])))
                    i += 2
                    continue
        out.append(a)
        i += 1
    return out


def _unlink_visitor(t):
    """Forget which visitor this track is (visitors.py decides again from the next evidence)."""
    for k in ("_visitor", "_counted", "_zone_s", "_zone_t", "visitor"):
        if hasattr(t, k):
            delattr(t, k)


_serial = [0]


def _sim(a, b):
    """Cosine similarity of two unit fingerprints, or None."""
    return None if a is None or b is None else float(a @ b)


def same_name(a, b, min_ratio=0.7):
    """Two OCR readings of a name that are close enough to be the same person ('JON SMITH' / 'JOHN SMITH')."""
    import difflib
    na, nb = "".join(a.split()).casefold(), "".join(b.split()).casefold()
    return na == nb or difflib.SequenceMatcher(None, na, nb).ratio() >= min_ratio


def _at_lens(box, depth_mm, min_area=0.12, max_valid=0.4):
    """A big box whose middle has mostly no measurable depth: something right at the lens (a hand
    reaching in, the robot's own fingers) - closer than the depth camera's ~0.28 m minimum. A person
    that big in the frame is within ~1.5 m, where their body always has depth. Not a person."""
    H, W = depth_mm.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if (x2 - x1) * (y2 - y1) < min_area * W * H:
        return False
    w, h = x2 - x1, y2 - y1
    step = max(2, w // 80)
    patch = depth_mm[y1 + h // 5:y2 - h // 5:step, x1 + w // 4:x2 - w // 4:step]
    return patch.size > 0 and float(np.mean(patch > 0)) < max_valid


def person_xyz(box, depth_mm, intr, all_candidates=False):
    """3-D position (m, camera frame) of a person in this box.

    Distance = the main depth cluster in the box: the surface with the most pixels (10 cm bins), and of
    two similar-sized surfaces the nearer one (the person stands in front of the wall). A fixed patch in
    the box centre is not used: when someone is close and fills the frame, it lands on the wall behind
    their head."""
    if depth_mm is None:
        return [] if all_candidates else None
    x1, y1, x2, y2 = box[:4]
    H, W = depth_mm.shape[:2]
    h = y2 - y1
    step = max(2, int(min(x2 - x1, h) // 60))                      # ~60 x 60 samples whatever the size
    patch = depth_mm[max(0, int(y1 + 0.1 * h)):min(H, int(y2 - 0.1 * h)):step, max(0, int(x1)):min(W, int(x2)):step]
    ok = (patch > 150) & (patch < 9000)
    vals = patch[ok] / 1000.0
    if vals.size < 30:
        return [] if all_candidates else None
    # pixels near the box's vertical centre line count more: that's where the person's own body is
    # (a held badge / box, an arm, or a person passing in front cover only part of it)
    pw = patch.shape[1]
    wx = 1.0 - np.abs(np.arange(pw) - (pw - 1) / 2) / (pw / 2 + 1e-6)
    wts = np.broadcast_to(0.15 + wx, patch.shape)[ok]
    hist, edges = np.histogram(vals, bins=np.arange(0.15, 9.05, 0.1), weights=wts)
    hist = np.convolve(hist, [1, 2, 1], mode="same")
    # candidate surfaces, best first: the biggest (of two near-equal ones, the nearer), then the others
    peaks = [k for k in range(len(hist)) if hist[k] > 0 and hist[k] >= hist[max(0, k - 1)] and
             hist[k] >= hist[min(len(hist) - 1, k + 1)] and hist[k] >= 0.25 * hist.max()]
    top = max(hist[k] for k in peaks)
    peaks.sort(key=lambda k: (0 if hist[k] >= 0.85 * top else 1, k if hist[k] >= 0.85 * top else -hist[k]))
    out = []
    for k in peaks[:3]:
        c = (edges[k] + edges[k + 1]) / 2
        if any(abs(c - o[2]) < 0.3 for o in out):
            continue
        sel = vals[np.abs(vals - c) < 0.2]
        z = float(np.median(sel)) if sel.size else float(c)
        ys, xs = np.nonzero((patch > 0) & (np.abs(patch / 1000.0 - z) < 0.2))
        u = x1 + (xs.mean() * step if xs.size else (x2 - x1) / 2)
        v = max(0, int(y1 + 0.1 * h)) + (ys.mean() * step if ys.size else 0.4 * h)
        out.append(np.array([(u - intr.ppx) * z / intr.fx, (v - intr.ppy) * z / intr.fy, z]))
    if not all_candidates:
        return out[0]
    return out


def plausible_person(box, xyz, intr, min_m=0.3, thin_m=0.1, max_h_m=2.3, max_w_m=1.6):
    """Is this box, at its measured distance, the real size of a (part of a) person?
    Rejects hands / arms / objects (a hand on a mouse is ~5 x 10 cm) and boxes whose depth is the wall
    behind them (a tall box at the wall's distance would be a person several metres tall). No depth -> can't judge -> True."""
    if xyz is None or intr is None:
        return True
    z = float(xyz[2])
    w_m = (box[2] - box[0]) * z / intr.fx
    h_m = (box[3] - box[1]) * z / intr.fy
    return max(w_m, h_m) >= min_m and min(w_m, h_m) >= thin_m and h_m <= max_h_m and w_m <= max_w_m


def _hist(color, X1, Y1, X2, Y2):
    if X2 - X1 < 8 or Y2 - Y1 < 8:
        return None
    hsv = cv2.cvtColor(cv2.resize(color[Y1:Y2, X1:X2], (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    return cv2.normalize(cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]), None).flatten()


def appearance(color, box, xyz=None, intr=None, min_dist=1.0):
    """What a person looks like: {"shirt": colour histogram of the upper body, "pants": of the legs,
    "top": height of the top of the head above the camera axis in metres}.

    Only for a person at least min_dist away with the head in frame: up close the box is mostly hands,
    badge, desk and the colours change frame to frame, so no look is returned there and matching falls
    back to position only. Trousers only when the legs are in frame. None without a colour frame."""
    if color is None:
        return None
    H, W = color.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    w, h = x2 - x1, y2 - y1
    if xyz is None or float(xyz[2]) < min_dist or y1 <= 0.02 * H or h <= 120:
        return None
    X1, X2 = max(0, x1 + int(0.1 * w)), min(W, x2 - int(0.1 * w))
    shirt = _hist(color, X1, max(0, y1 + int(0.08 * h)), X2, min(H, y1 + int(0.5 * h)))
    legs = y2 < 0.98 * H and h >= 1.6 * max(w, 1)
    pants = _hist(color, X1, max(0, y1 + int(0.6 * h)), X2, min(H, y1 + int(0.95 * h))) if legs else None
    top = float((intr.ppy - y1) * float(xyz[2]) / intr.fy) if intr is not None else None
    return {"shirt": shirt, "pants": pants, "top": top}


def _bh(a, b):
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def app_dist(a, b, veto=(0.6, 0.65, 0.18)):
    """(distance 0..1, clearly_different) between two looks; (None, False) if either is unknown.
    Clearly different = shirt colours apart > veto[0], or trousers > veto[1], or height differs > veto[2] m."""
    if a is None or b is None or a["shirt"] is None or b["shirt"] is None:
        return None, False
    ds = [_bh(a["shirt"], b["shirt"])]
    different = ds[0] > veto[0]
    if a["pants"] is not None and b["pants"] is not None:
        dp = _bh(a["pants"], b["pants"])
        ds.append(dp)
        different |= dp > veto[1]
    # (height of the head, a["top"], is NOT compared: it is measured from the camera's axis, so it moves
    # whenever the robot's wrist pitches or rises - 10 deg of pitch at 1.5 m is ~0.26 m)
    return float(np.mean(ds)), different


class Kalman3D:
    """Constant-velocity Kalman filter on a 3-D point: state (x, y, z, vx, vy, vz), metres and m/s.
    Knows how unsure it is: the uncertainty grows while a person is not seen, so the search radius for
    matching grows exactly as much as needed (instead of a fixed rule)."""
    def __init__(self, xyz, pos_var=0.05 ** 2, vel_var=0.3 ** 2, accel=1.0, meas_var=0.15 ** 2):
        # noise levels: depth on a moving person is noisier than the camera spec
        self.x = np.r_[np.asarray(xyz, float), np.zeros(3)]
        self.P = np.diag([pos_var] * 3 + [vel_var] * 3)
        self.q, self.r = accel, meas_var              # walking acceleration (m/s^2), depth noise (m^2)

    def _F(self, dt):
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        return F

    def _Q(self, dt):
        q = self.q ** 2
        G = np.r_[np.full(3, 0.5 * dt * dt), np.full(3, dt)]
        Q = np.zeros((6, 6))
        for i in range(3):                             # per axis: [pos, vel] block
            g = np.array([G[i], G[i + 3]])
            Q[np.ix_([i, i + 3], [i, i + 3])] = np.outer(g, g) * q
        return Q

    def predict(self, dt):
        """(predicted position, its standard deviation in metres) dt seconds ahead, without changing state."""
        dt = min(max(dt, 0.0), 1.0)
        F = self._F(dt)
        x = F @ self.x
        P = F @ self.P @ F.T + self._Q(dt)
        return x[:3], float(np.sqrt(np.trace(P[:3, :3]) / 3))

    def update(self, xyz, dt):
        dt = min(max(dt, 1e-3), 1.0)
        F = self._F(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self._Q(dt)
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        S = H @ self.P @ H.T + np.eye(3) * self.r
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(xyz, float) - H @ self.x)
        self.P = (np.eye(6) - K @ H) @ self.P

    @property
    def vel(self):
        return self.x[3:]


class Person:

    def __init__(self, box, conf, xyz, now, hist=None):
        self.id = None                               # display id, given once the track is confirmed
        _serial[0] += 1
        self.serial = _serial[0]                     # unique for the program's life (memory ids get reused)
        self.frame = None                            # coordinates of kf: "room" (robot pose) or "camera"
        self.hist = hist                             # clothing colours (running average)
        self.at_edge = False                         # last box touched the left/right frame edge
        self.pending_identity = None                 # identity hidden until the badge is read again
        self.box, self.conf, self.xyz = tuple(box[:4]), conf, xyz
        self.kf = Kalman3D(xyz) if xyz is not None else None
        self.occluded_until = 0.0                    # hidden behind a nearer person: kept longer
        self.emb = None                              # re-identification fingerprint (running average)
        self.face = FaceTemplate()                   # face fingerprint of this sighting (face_id.py)
        self.face_match = None                       # code recognised by face (shown) / None
        self.vel = np.zeros(3)
        self.v_radial = 0.0
        self.first_seen = self.last_seen = now
        self.hits = 1
        self.state = "PRESENT"
        self.still_since = None
        self.identity = None
        self.identified_at = None
        self.name = None                             # printed name read off the badge (OCR)
        self.returning = False                       # identity was seen recently (don't re-greet)
        self.badge = None                            # (quad, dist) of this person's badge, this frame
        self.badge_seen = None

    @property
    def dist(self):
        return float(np.linalg.norm(self.xyz)) if self.xyz is not None else None

    def predict(self, now):
        """Where this person should be now (Kalman filter), or None without depth."""
        return self.predict_std(now)[0]

    def predict_std(self, now):
        if self.kf is None:
            return (None, None) if self.xyz is None else (self.xyz, 0.3)
        return self.kf.predict(now - self.last_seen)

    def to_dict(self, now):
        return {"id": self.id, "state": self.state, "dist": round(self.dist, 2) if self.dist else None,
                "speed": round(float(-self.v_radial), 2), "identity": self.identity, "name": self.name, "returning": self.returning,
                "pending": self.pending_identity is not None,
                "face": "recognised" if self.face_match and self.face_match == self.identity else
                        "seen" if self.face.ready else None,
                "has_badge": self.badge is not None, "age_s": round(now - self.first_seen, 1),
                "box": [round(float(v)) for v in self.box]}


class PersonTracker:
    def __init__(self, hold_s=2.5, gate_m=0.6, high_conf=0.5, min_hits=2, far_m=2.5, engage_m=1.2,
                 approach_mps=0.2, still_mps=0.3, engage_after_s=1.0, regreet_s=300.0,
                 veto=(0.6, 0.65, 0.18), reverify_s=0.5, exit_hold_s=0.7, edge_frac=0.03, relink_s=10.0,
                 occlusion_hold_s=5.0, reid=None, reid_veto=0.42, reid_same=0.8):
        self.hold_s, self.gate_m, self.high_conf, self.min_hits = hold_s, gate_m, high_conf, min_hits
        self.far_m, self.engage_m, self.approach_mps = far_m, engage_m, approach_mps
        self.still_mps, self.engage_after_s, self.regreet_s = still_mps, engage_after_s, regreet_s
        self.veto, self.reverify_s = veto, reverify_s
        self.exit_hold_s, self.edge_frac = exit_hold_s, edge_frac
        self.occlusion_hold_s = occlusion_hold_s
        self._R = self._t = self._to_raw = None           # robot pose of this update (None: camera frame)
        self.merged_pairs = []                            # (kept, dropped) duplicate tracks this update
        # re-identification fingerprints (reid.py, OSNet): the same person scores high frame to frame,
        # different people lower. < reid_veto (0.42): clearly someone else; >= reid_same (0.8): surely the
        # same person
        self.reid, self.reid_veto, self.reid_same = reid, reid_veto, reid_same
        self._next_id = 1
        self.lost, self.relink_s = [], relink_s           # recently lost people (get their number back)
        self.tracks = []
        self.rejected = []                            # last frame's detections that failed the size check
        self.seen = {}                                # identity -> last time confirmed (re-greet memory)
        self.names = {}                               # identity (QR code) -> printed name
        self.details = {}                             # identity (QR code) -> {"company", "role"} printed on the badge
        self.faces = {}                               # identity (QR code) -> FaceTemplate (memory only)
        self.events = []                              # (time, text) for the UI log

    # ------------------------------------------------------------------ people
    def update(self, detections, depth_mm, intr, now=None, color=None, pose=None, to_raw=None):
        """detections: [(x1, y1, x2, y2, conf)] from the person detector (this frame);
        color: the frame (BGR) for the clothing-colour check (optional);
        pose: (R 3x3, t 3) camera -> room, from the robot (optional). With it, people are tracked in fixed
        room coordinates, so the arm's own movement doesn't look like people moving;
        to_raw: maps a 3-D point from the (levelled) frame to the raw camera frame the pose refers to."""
        now = time.time() if now is None else now
        self._R, self._t = (np.asarray(pose[0], float), np.asarray(pose[1], float)) if pose is not None else (None, None)
        self._to_raw = to_raw
        # people who left at the frame edge are gone: forget them sooner (someone else may walk in).
        # Confirmed people who are dropped go to a "recently lost" list, so they get their number back
        # if they reappear soon after (see _relink).
        keep = []
        for t in self.tracks:
            hold = self.exit_hold_s if t.at_edge else self.hold_s
            if now < t.occluded_until:
                hold = max(hold, self.occlusion_hold_s)  # hidden behind a nearer person: keep longer
            if now - t.last_seen <= hold:
                keep.append(t)
            elif t.id is not None:
                self.lost.append(t)
        self.tracks = keep
        self.lost = [t for t in self.lost if now - t.last_seen <= self.relink_s][-20:]
        dets, self.rejected = [], []
        detections = _join_split(list(detections), depth_mm, intr)
        for d in detections:
            # the first depth surface in the box that gives a person-sized box (a badge / box held up close
            # in front of the body is skipped); none -> not a person (a hand on a mouse, an arm)
            cands = person_xyz(d, depth_mm, intr, all_candidates=True) if depth_mm is not None else []
            xyz = next((c for c in cands if plausible_person(d, c, intr)), None)
            if depth_mm is not None and _at_lens(d, depth_mm):
                self.rejected.append(d)               # a hand right at the lens, too close to measure
            elif cands and xyz is None:
                self.rejected.append(d)
            else:
                dets.append((d, xyz))
        feats = [appearance(color, d, xyz, intr) for d, xyz in dets]
        wpos = [self._world(xyz) for _, xyz in dets]      # positions in room coordinates (= camera without pose)
        frame = "room" if self._R is not None else "camera"
        for t in self.tracks:                             # the robot pose came or went: re-seed the filters
            if t.frame != frame:
                if t.frame is not None and t.xyz is not None:
                    t.kf = Kalman3D(self._world(t.xyz))     # (velocity unknown again, uncertainty restarts)
                t.frame = frame
        embs = self.reid.embed(color, [d for d, _ in dets]) if (self.reid is not None and color is not None and dets) \
            else [None] * len(dets)
        high = [k for k, (d, _) in enumerate(dets) if d[4] >= self.high_conf]
        low = [k for k, (d, _) in enumerate(dets) if d[4] < self.high_conf]
        unmatched_tracks = list(range(len(self.tracks)))
        matched = {}
        for group in (high, low):                     # ByteTrack: confident first, weak ones second
            if not group or not unmatched_tracks:
                continue
            cost = np.full((len(unmatched_tracks), len(group)), 9.0)
            for a, ti in enumerate(unmatched_tracks):
                t = self.tracks[ti]
                pred, pstd = t.predict_std(now)
                for b, di in enumerate(group):
                    d, xyz = dets[di]
                    iou = _iou(t.box, d)
                    sim = _sim(t.emb, embs[di])
                    if sim is not None:               # fingerprint available: it decides how alike they look
                        if sim < self.reid_veto and t.hits >= 2:
                            continue                  # clearly someone else
                        extra = 0.6 * (1.0 - sim)
                    else:
                        ad, different = app_dist(t.hist, feats[di], self.veto) if t.hits >= 2 else (None, False)
                        if different:
                            continue                  # clearly someone else (clothes)
                        extra = 0.5 * ad if ad is not None else 0.0
                    # search radius: 3 x the filter's uncertainty (grows while someone is unseen), >= gate_m
                    gate = max(self.gate_m, 3.0 * pstd) if pstd is not None else self.gate_m
                    if pred is not None and xyz is not None:
                        dist3 = float(np.linalg.norm(pred - wpos[di]))
                        if dist3 < gate:
                            cost[a, b] = dist3 / gate + 0.5 * (1 - iou) + extra
                        elif iou > 0.3 and sim is not None and sim >= 0.75:
                            # the depth reading jumped (hand / badge vs body up close) but the box barely
                            # moved and the fingerprint says it's them
                            cost[a, b] = 1.0 + 0.5 * (1 - iou) + extra
                    elif iou > 0.2:
                        cost[a, b] = 1.5 * (1 - iou) + extra
            for a, b in _assign(cost, 2.0):
                matched[unmatched_tracks[a]] = group[b]
            unmatched_tracks = [ti for ti in unmatched_tracks if ti not in matched]
        W = getattr(intr, "width", None) or (color.shape[1] if color is not None else None)
        self._occlusion(unmatched_tracks, matched, dets, now)
        for ti, di in matched.items():
            t = self.tracks[ti]
            self._reverify(t, embs[di], now)
            self._refresh(t, *dets[di], now, wpos[di])
            self._update_look(t, feats[di])
            self._update_emb(t, embs[di])
            self._edge(t, W)
        used = set(matched.values())
        for di in high:                               # new people only from confident detections
            if di not in used:
                d, xyz = dets[di]
                t = Person(d, d[4], xyz, now, feats[di])
                t.kf = Kalman3D(wpos[di]) if wpos[di] is not None else None
                t.frame = frame
                t.emb = embs[di]
                self._edge(t, W)
                self.tracks.append(t)
        self._merge_duplicates(now)
        for t in list(self.tracks):
            if t.id is None and t.hits >= self.min_hits and self._absorb(t, now):
                continue
            if t.id is None and t.hits >= self.min_hits and not self._relink(t, now):
                t.id, self._next_id = self._next_id, self._next_id + 1
            t.badge = None if now - (t.badge_seen or -1e9) > 0.5 else t.badge
            self._state(t, now)
        return self.visible(now)

    def _occlusion(self, unmatched, matched, dets, now):
        """A known person not seen this frame, whose last box is now mostly covered by a NEARER person
        who was seen: they are hidden behind them, not gone. Kept up to occlusion_hold_s."""
        seen = [(dets[di][0], dets[di][1]) for di in matched.values()]
        for ti in unmatched:
            t = self.tracks[ti]
            if t.id is None or t.xyz is None:
                continue
            x1, y1, x2, y2 = t.box
            area = max((x2 - x1) * (y2 - y1), 1.0)
            for d, xyz in seen:
                if xyz is None or xyz[2] > t.xyz[2] - 0.3:
                    continue                               # not in front of them
                ix = max(0.0, min(x2, d[2]) - max(x1, d[0])) * max(0.0, min(y2, d[3]) - max(y1, d[1]))
                if ix / area >= 0.4:
                    if now >= t.occluded_until:
                        self.events.append((now, f"person {t.id}: hidden behind someone nearer"))
                        self.events = self.events[-20:]
                    t.occluded_until = now + 0.5         # renewed while the cover lasts
                    t.occluded = True
                    break

    def _edge(self, t, W):
        """Touching the left/right edge while not filling the frame: likely walking out of view. (Someone
        standing close fills the frame and touches the edges all the time - that's not leaving.)"""
        if W:
            m = self.edge_frac * W
            narrow = (t.box[2] - t.box[0]) < 0.5 * W
            t.at_edge = narrow and (t.box[0] <= m or t.box[2] >= W - m)

    def _relink(self, t, now, walk_mps=1.5, slack_m=0.8):
        """A newly confirmed person who is probably someone lost in the last relink_s seconds (walked out
        and back, or was hidden): they get their old number back. Plausible = they could have walked there
        in the time (slack_m + walk_mps per second) and their clothes aren't clearly different. Their name
        and code are NOT handed over directly: they wait ("checking badge") until the badge is read again."""
        best = None
        for o in self.lost:
            gap = now - o.last_seen
            if gap > self.relink_s or any(o.id == u.id for u in self.tracks if u is not t):
                continue
            if t.kf is not None and o.kf is not None and t.frame == o.frame:
                d = float(np.linalg.norm(t.kf.x[:3] - o.kf.x[:3]))      # same coordinates (room or camera)
                if d > slack_m + walk_mps * gap:
                    continue
            else:
                d = 1.0                                   # no depth: rely on the clothes check
            fs = o.face.sim(t.face)
            if fs is not None and fs <= FACE_DIFFERENT:
                continue                                  # a different face
            sim = _sim(o.emb, t.emb)
            if sim is not None:
                if sim < 0.6:
                    continue                              # doesn't look like them
                score = d - 2.0 * sim                     # nearer and more alike is better
            else:
                _, different = app_dist(o.hist, t.hist, self.veto)
                if different:
                    continue
                score = d
            if best is None or score < best[0]:
                best = (score, o, sim)
        if best is None:
            return False
        _, o, sim = best
        self.lost.remove(o)
        t.id, t.first_seen = o.id, o.first_seen
        if o.hist is not None and t.hist is None:
            t.hist = o.hist
        if o.emb is not None and t.emb is None:
            t.emb = o.emb
        code = o.identity or o.pending_identity
        sure = sim is not None and sim >= self.reid_same
        if code and sure and not any(u.identity == code for u in self.tracks if u is not t):
            t.identity, t.name, t.returning = code, o.name, False      # surely them: name and code back
        elif code:
            t.pending_identity, t.returning = code, False
        self.events.append((now, f"person {t.id}: back after {now - o.last_seen:.1f} s" +
                            ("" if not code else " - recognised" if sure else " - checking the badge again")))
        self.events = self.events[-20:]
        return True

    def _merge_duplicates(self, now, iou_min=0.6, dz_max=0.3, frames=3):
        """Two tracks on the same body (boxes overlapping a lot, same distance) for a few frames in a row:
        one person seen twice. The newer track is folded into the older one; merged_pairs tells the app
        (visitor list) which tracks were merged."""
        self.merged_pairs = []
        live = [t for t in self.tracks if t.last_seen == now]
        for i, a in enumerate(live):
            for b in live[i + 1:]:
                same = _iou(a.box, b.box) >= iou_min and a.xyz is not None and b.xyz is not None \
                    and abs(a.xyz[2] - b.xyz[2]) <= dz_max
                if same:
                    # never two people with different badges, or who clearly look different
                    ia, ib = a.identity or a.pending_identity, b.identity or b.pending_identity
                    s = _sim(a.emb, b.emb)
                    fs = a.face.sim(b.face)
                    if (ia and ib and ia != ib) or (s is not None and s < self.reid_veto) or \
                            (fs is not None and fs <= FACE_DIFFERENT):
                        same = False
                key = b.serial
                cnt = {k: v for k, v in getattr(a, "_dup", {}).items() if any(u.serial == k for u in live)}
                cnt[key] = cnt.get(key, 0) + 1 if same else 0
                a._dup = cnt
                if cnt[key] >= frames and b in self.tracks and a in self.tracks:
                    keep, drop = (a, b) if a.first_seen <= b.first_seen else (b, a)
                    if keep.identity is None and drop.identity is not None:
                        keep.identity, keep.name, keep.returning = drop.identity, drop.name, drop.returning
                    if keep.id is None:
                        keep.id = drop.id
                    keep.hits += drop.hits
                    self.tracks.remove(drop)
                    self.merged_pairs.append((keep, drop))
                    if drop.id is not None:
                        self.events.append((now, f"person {drop.id} was person {keep.id} (seen twice) - merged"))
                        self.events = self.events[-20:]

    def _absorb(self, t, now):
        """A newly confirmed track that is surely a person we still hold but lost sight of a moment ago
        (their match failed - e.g. a depth jump up close): the old track continues at the new place."""
        if t.emb is None:
            return False
        best = None
        for o in self.tracks:
            if o is t or o.id is None or o.last_seen >= now or o.emb is None:
                continue                                   # only people not seen this frame
            s = float(o.emb @ t.emb)
            fs = o.face.sim(t.face)
            if fs is not None and fs <= FACE_DIFFERENT:
                continue                                   # their faces say someone else
            if s >= self.reid_same and (best is None or s > best[0]):
                best = (s, o)
        if best is None:
            return False
        o = best[1]
        o.box, o.conf, o.xyz, o.last_seen, o.hits = t.box, t.conf, t.xyz, t.last_seen, o.hits + t.hits
        if t.kf is not None:
            o.kf = Kalman3D(t.kf.x[:3])                    # restart motion from the new position
        o.at_edge = t.at_edge
        self.tracks.remove(t)
        return True

    def _update_emb(self, t, e):
        """Running average fingerprint, learned only from detections that look like this person."""
        if e is None:
            return
        if t.emb is None:
            t.emb = e
            return
        s = float(t.emb @ e)
        if s >= 0.6:
            m = 0.9 * t.emb + 0.1 * e
            t.emb = m / (np.linalg.norm(m) + 1e-9)

    def _update_look(self, t, f):
        """Running average of the person's look, learned only from frames that look like them."""
        if f is None:
            return
        if t.hist is None or t.hist["shirt"] is None:
            t.hist = dict(f)
            return
        ad, different = app_dist(t.hist, f, self.veto)
        if different or (ad is not None and ad >= 0.45):
            return
        L = t.hist
        L["shirt"] = cv2.normalize(0.85 * L["shirt"] + 0.15 * f["shirt"], None).flatten()
        if f["pants"] is not None:
            L["pants"] = f["pants"] if L["pants"] is None else \
                cv2.normalize(0.85 * L["pants"] + 0.15 * f["pants"], None).flatten()
        if f["top"] is not None:
            L["top"] = f["top"] if L["top"] is None else 0.85 * L["top"] + 0.15 * f["top"]

    def _reverify(self, t, emb, now):
        """Matched again after being lost for more than reverify_s (or after touching the frame edge):
        the track continues, but the name/code wait for the badge to be read again - a look-alike may
        have stepped into the spot. Unless the re-identification fingerprint surely matches (>= reid_same)."""
        gap = now - t.last_seen
        if gap > 0.15:
            t._gap_t = now                                # a break in view (see set_name)
        # a real gap only: someone standing at the robot often touches the frame edge every frame
        if gap <= (0.15 if t.at_edge else self.reverify_s):
            return
        sim = _sim(t.emb, emb)
        if sim is not None and sim >= self.reid_same:
            return                                    # surely the same person: keep name and code
        if gap <= self.reverify_s and (sim is None or sim >= 0.6):
            # a short blink at the frame edge: the crop is cut off there, so the fingerprint scores lower
            # than in the open; only a clearly different fingerprint re-checks (stops "checking badge" flicker)
            return
        # not sure it's the same person: the visitor list decides again from scratch (by badge, or by
        # fingerprint for people without a readable badge) - a stranger must not be counted as them
        _unlink_visitor(t)
        t.face, t.face_match = FaceTemplate(), None   # whose face this is gets decided again too
        if t.identity is None:
            return
        t.pending_identity, t.identity, t.name = t.identity, None, None
        t.returning = False
        self.events.append((now, f"person {t.id}: lost {gap:.1f} s - checking the badge again"))
        self.events = self.events[-20:]

    def _world(self, xyz):
        """Camera-frame point -> room coordinates (unchanged without a robot pose)."""
        if xyz is None:
            return None
        p = np.asarray(xyz, float)
        if self._R is None:
            return p
        if self._to_raw is not None:
            p = np.asarray(self._to_raw(p), float)
        return self._R @ p + self._t

    def _refresh(self, t, d, xyz, now, w=None):
        dt = max(now - t.last_seen, 1e-3)
        w = self._world(xyz) if w is None else w
        if w is not None:
            if t.kf is None:
                t.kf = Kalman3D(w)
            else:
                t.kf.update(w, dt)
            t.vel = t.kf.vel.copy()
            rel = t.kf.x[:3] - (self._t if self._t is not None else 0.0)
            r = float(np.linalg.norm(rel))
            # speed toward (-) / away from (+) the camera: velocity along the line of sight
            t.v_radial = float(t.kf.vel @ rel / r) if r > 1e-6 else 0.0
        if xyz is not None:
            t.xyz = xyz
        t.box, t.conf, t.last_seen = tuple(d[:4]), d[4], now
        t.hits += 1

    def _state(self, t, now):
        r = t.dist
        speed = float(np.linalg.norm(t.vel))
        if speed < self.still_mps:
            t.still_since = t.still_since or now
        else:
            t.still_since = None
        prev = t.state
        if t.identity and t.v_radial > self.approach_mps and (r is None or r > self.engage_m):
            t.state = "LEAVING"
        elif t.identity:
            t.state = "IDENTIFIED"
        elif r is not None and r > self.far_m:
            t.state = "FAR"
        elif r is not None and r <= self.engage_m and t.still_since and now - t.still_since >= self.engage_after_s:
            t.state = "ENGAGED"
        elif t.v_radial < -self.approach_mps:
            t.state = "APPROACHING"
        elif prev == "ENGAGED" and r is not None and r <= self.engage_m * 1.15:
            t.state = "ENGAGED"                       # hysteresis: small shifts don't drop engagement
        else:
            t.state = "PRESENT"

    def visible(self, now):
        """Confirmed tracks seen in the last frame or so (tentative ones need min_hits)."""
        return [t for t in self.tracks if t.hits >= self.min_hits and now - t.last_seen <= 0.5]

    # ------------------------------------------------------------------ badges and identities
    def owner(self, box, dist=None, now=None):
        """The visible person a badge box (x1, y1, x2, y2) belongs to, or None."""
        now = time.time() if now is None else now
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        best, best_cost = None, 9.0
        for t in self.visible(now):
            x1, y1, x2, y2 = t.box
            mx = 0.05 * (x2 - x1)
            if not (x1 - mx <= cx <= x2 + mx and y1 <= cy <= y2):
                continue
            dz = abs(dist - t.xyz[2]) if (dist is not None and t.xyz is not None) else 0.0
            if dz > 0.35:
                continue
            cost = dz + abs(cx - (x1 + x2) / 2) / max(x2 - x1, 1)
            if cost < best_cost:
                best, best_cost = t, cost
        return best

    def attach_badges(self, badges, now=None):
        """badges: [(quad (4x2), dist)]. One badge per person, one person per badge."""
        now = time.time() if now is None else now
        people = self.visible(now)
        if not badges or not people:
            return
        cost = np.full((len(badges), len(people)), 9.0)
        for i, (quad, dist) in enumerate(badges):
            q = np.asarray(quad)
            box = (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max())
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            for j, t in enumerate(people):
                x1, y1, x2, y2 = t.box
                mx = 0.05 * (x2 - x1)
                if not (x1 - mx <= cx <= x2 + mx and y1 <= cy <= y2):
                    continue
                dz = abs(dist - t.xyz[2]) if (dist is not None and t.xyz is not None) else 0.0
                if dz <= 0.35:
                    cost[i, j] = dz + abs(cx - (x1 + x2) / 2) / max(x2 - x1, 1)
        for i, j in _assign(cost, 9.0):
            people[j].badge, people[j].badge_seen = badges[i], now

    def identify(self, text, qr_box, dist=None, now=None):
        """A confirmed QR read at qr_box: give the identity to its owner. Returns the person or None."""
        now = time.time() if now is None else now
        t = self.owner(qr_box, dist, now)
        if t is None:
            return None
        t._qr_t = now                                     # (this person's badge QR read just now)
        if t.identity != text:
            # the same identity can't be two people: take it from any other (older) track
            for o in self.tracks:
                if o is not t and o.identity == text:
                    o.identity, o.name = None, None
                if o is not t and o.pending_identity == text:
                    o.pending_identity = None
            last = self.seen.get(text)
            confirmed = t.pending_identity == text        # same person, badge re-read after a gap
            t.returning = (not confirmed and last is not None and now - last < self.regreet_s
                           and t.identity is None)
            t.pending_identity = None
            if t.face_match and t.face_match != text:
                self.events.append((now, f"person {t.id}: badge {text} overrides the face match {t.face_match}"))
            t.face_match = None
            t.identity, t.identified_at = text, now
            t.name = self.names.get(text)             # name already read for this code (memory), else none yet
            self.events.append((now, f"person {t.id}: {text}" + (" (returning)" if t.returning else "")))
            self.events = self.events[-20:]
        self.seen[text] = now
        return t

    def details_of(self, t):
        """{"company", "role"} for a tracked person: by their code, else what was read with their name."""
        d = self.details.get(t.identity) if t.identity else None
        if d is None:
            nd = getattr(t, "_details", None)
            d = nd[1] if nd and nd[0] == t.name else None
        return d or {"company": None, "role": None}

    def set_name(self, name, badge_box, dist=None, now=None, details=None):
        """A confirmed badge name at badge_box: give it to the badge's owner (and remember it by code).
        details: {"company", "role"} read with it (optional)."""
        t = self.owner(badge_box, dist, now)
        if t is None:
            return None
        now = time.time() if now is None else now
        # the badge is the final word: a confirmed name that isn't the one known for this person's code
        # means it's someone else (e.g. a look-alike in the same spot) - drop the code at once
        for code in (t.identity, t.pending_identity):
            known = self.names.get(code) if code else None
            qr_t = getattr(t, "_qr_t", None)
            if known and not same_name(known, name) and code == t.identity and t.face_match is None and \
                    qr_t is not None and qr_t >= getattr(t, "_gap_t", -1e9) and now - qr_t <= 3.0:
                # this code was just read off THIS person's badge, with no break in view since: the badge is
                # theirs, so the name remembered for the code was the misread (e.g. a banner word) - correct
                # it and keep the code (a look-alike stepping in would have caused a break)
                self.names[code] = name
                self.events.append((now, f"person {t.id}: name for {code} corrected: {known} -> {name}"))
                continue
            if known and not same_name(known, name):
                if t.identity == code:
                    t.identity, t.returning = None, False
                else:
                    t.pending_identity = None
                _unlink_visitor(t)                        # not that visitor either: the list decides again
                self.events.append((now, f"person {t.id}: badge says {name}, not {known} - code dropped"))
        if t.name != name:
            t.name = name
            self.events.append((now, f"person {t.id}: name {name}"))
        self.events = self.events[-20:]
        if t.identity:
            self.names[t.identity] = name
        if details and any(details.values()):
            old = getattr(t, "_details", None)
            keep = old[1] if old and old[0] == name else {}
            d = {k: details.get(k) or keep.get(k) for k in ("company", "role")}
            t._details = (name, d)
            if t.identity:
                self.details[t.identity] = d
        return t

    # ------------------------------------------------------------------ faces
    def add_faces(self, results, now=None):
        """Face fingerprints from face_id.FaceService: [(track serial, 128-d unit vector)].
        - each sighting builds its own face template (only from views that agree with it);
        - the recent views clearly differ from the template: someone else is in this tracked spot now;
        - a badge-confirmed person's template is remembered by their code (in memory only);
        - a person with no identity yet whose face matches a remembered code gets it ("recognised by face").
          The badge stays the final word: a different code read later replaces it (identify)."""
        now = time.time() if now is None else now
        by = {t.serial: t for t in self.tracks}
        touched = []
        for serial, e in results:
            t = by.get(serial)
            if t is None:
                continue
            f = t.face
            learn = not f.ready or float(f.vec @ e) >= 0.3
            f.add(e, learn=learn)
            touched.append(t)
            r = f.recent_vec()
            # someone else now: a settled template (>= 5 views), and the last 3 views each disagree with it
            # and together clearly differ (poor close-ups of one person alone don't trigger it)
            if f.n >= 5 and r is not None and float(f.vec @ r) <= FACE_DIFFERENT and \
                    all(float(f.vec @ x) < 0.3 for x in f.recent):
                self._face_changed(t, now)
        for t in dict.fromkeys(touched):
            if t.face.ready:
                self._face_identity(t, now)

    def _face_changed(self, t, now):
        """The last few faces in this track aren't the face it started with: probably a different person.
        Like a gap: the code waits ("checking badge") - their badge, or their face matching the code's
        remembered face, gives it back; a face that clearly isn't that code's drops it (_face_identity)."""
        recent = t.face.recent[-3:]
        t.face, t.face_match = FaceTemplate(), None
        for e in recent:
            t.face.add(e)
        _unlink_visitor(t)
        if t.identity:
            self.events.append((now, f"person {t.id}: face changed - checking the badge again"))
            self.events = self.events[-20:]
            t.pending_identity = t.identity
        t.identity, t.name, t.returning = None, None, False

    def _face_identity(self, t, now):
        f = t.face
        if t.identity:
            known = self.faces.get(t.identity)
            if known is None:
                if t.face_match is None:                 # badge-confirmed: remember their face by code
                    k = FaceTemplate()
                    k.sum, k.n = f.vec * f.n, f.n
                    self.faces[t.identity] = k
            elif t.face.n > getattr(t, "_face_fed", 0):
                s = float(known.vec @ f.vec)
                if s >= 0.4:
                    known.add(f.vec)                      # keep up with lighting / glasses
                t._face_fed = t.face.n
            return
        # no identity: does this face belong to someone we know?
        held = {u.identity for u in self.tracks if u is not t and u.identity}
        best = None
        for code, k in self.faces.items():
            if code in held or not k.ready:
                continue
            s = float(k.vec @ f.vec)
            if best is None or s > best[0]:
                best = (s, code)
        pend = t.pending_identity
        if pend and pend in self.faces and self.faces[pend].ready and float(self.faces[pend].vec @ f.vec) <= FACE_DIFFERENT:
            t.pending_identity = None                     # waiting for this code's badge, but the face says no
            self.events.append((now, f"person {t.id}: face is not {pend}'s - not them"))
            self.events = self.events[-20:]
        if best is None or best[0] < FACE_SAME:
            return
        code = best[1]
        last = self.seen.get(code)
        confirmed = t.pending_identity == code
        t.returning = not confirmed and last is not None and now - last < self.regreet_s
        t.pending_identity = None
        t.identity, t.identified_at, t.face_match = code, now, code
        t.name = self.names.get(code)
        self.seen[code] = now
        self.events.append((now, f"person {t.id}: recognised by face - {t.name or code}"
                            + (" (returning)" if t.returning else "")))
        self.events = self.events[-20:]

    def clear_faces(self):
        """Forget every face (list cleared / face matching switched off)."""
        self.faces = {}
        for t in self.tracks + self.lost:
            t.face, t.face_match = FaceTemplate(), None

    def priority(self, t):
        """Sort key: who to scan first."""
        return (t.identity is not None, STATE_RANK.get(t.state, 9), t.dist if t.dist is not None else 9.0)

    def badge_priority(self, box, dist=None, now=None):
        """Sort key for a badge box via its owner (badges with no owner go after owned ones)."""
        t = self.owner(box, dist, now)
        return self.priority(t) if t is not None else (False, 8, dist if dist is not None else 9.0)

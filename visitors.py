"""Visitor registry: the running list of unique people who came up to be scanned.

Tracking (person_tracker.py) follows bodies from frame to frame; its P-numbers are short-lived. This
module decides who counts as a VISITOR - one entry per real person, however often they leave and come
back - and keeps the list saved to disk.

WHO IS COUNTED (the interaction zone)
  A tracked person becomes a visitor only when they interact with the demo: they are within zone_m
  (1.5 m) for at least dwell_s (1 s) in total, or their badge (QR code or printed name) is read while
  they are within zone_m. People passing further away, or brushing through, are never counted.

EVIDENCE, strongest first
  1. QR code - exact text, error-corrected, already confirmed by 2 agreeing reads (badge_tracker). It is
     the primary key: two different codes are NEVER the same visitor.
  2. Printed name (OCR) - compared fuzzily (OCR can get one or two letters wrong; see name_similarity).
     Names are not unique (two JOHN SMITHs): a name alone never joins two visitors with different
     codes, and a name-only match must be clear (>= name_match and well ahead of the next candidate).
  3. Re-identification fingerprint (reid.py), or clothing colours without it - only to avoid re-counting
     a person WITHOUT a readable badge who steps away and comes back (10 min / 2 min).

MERGING RULES (when evidence arrives for a tracked person)
  * QR code known      -> that visitor (a provisional visitor for the same body is merged into it).
  * QR code new        -> new visitor (or the body's provisional / name-only visitor gets the code,
                          unless that visitor already has a different code).
  * name only          -> the one visitor whose name matches clearly; ambiguous -> no merge, wait.
  * nothing (no badge) -> provisional visitor; merged later if a code/name turns up for that body.
  A name that disagrees with the name known for the code (not a near-miss) is a CONFLICT: kept as a
  low-weight alias, lowers confidence, and the QR code still decides.

CONFIDENCE (0..1) per visitor: code reads, name reads, agreement between them, conflicts (see _score).
REPEAT SCANS: a visitor seen again after revisit_s counts one more VISIT, never another person.

    reg = VisitorRegistry("dataset/visitors.json")
    reg.observe(track, now)          # every frame, for every visible tracked person
    reg.count(), reg.summary()       # running count and list (for the web page / robot)
"""
import difflib
import json

import numpy as np

from face_id import FaceTemplate, SAME as FACE_SAME, DIFFERENT as FACE_DIFFERENT
import os
import threading
import time
import unicodedata


def norm_name(s):
    """Comparable form of a name: accents removed, letters only, upper case ('José  O'Neil' -> 'JOSEONEIL')."""
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if c.isalpha()).upper()


def _lev(a, b):
    """Edit distance (insert / delete / replace one letter = 1)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# letters OCR commonly confuses on badge fonts: a swap between these costs half
_CONFUSE = [set("O0QD"), set("I1LJ"), set("S5"), set("B8"), set("Z2"), set("G6C"), set("UV"), set("MN"), set("EF")]


def name_similarity(a, b):
    """0..1. 1 = same name; one or two OCR-style letter errors in a full name stay >= ~0.85; different
    names (JANE DOE / JOHN SMITH) fall far below. Word order is ignored (DOE JANE = JANE DOE)."""
    na, nb = norm_name(a), norm_name(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    wa = "".join(sorted(norm_name(w) for w in (a or "").split()))
    wb = "".join(sorted(norm_name(w) for w in (b or "").split()))
    if wa and wa == wb:
        return 0.98                                    # same words, other order
    sa = {norm_name(w) for w in (a or "").split() if len(norm_name(w)) >= 2}
    sb = {norm_name(w) for w in (b or "").split() if len(norm_name(w)) >= 2}
    if sa and sb and (sa < sb or sb < sa):
        # one is part of the other: 'JANE' / 'JANE DOE' - they agree, but a single word alone is weak
        # evidence of WHO it is (many JOHNs): 0.8, below name_match, so it never merges anyone by itself
        return 0.9 if min(len(sa), len(sb)) >= 2 else 0.8
    d = _lev(na, nb)
    # cheaper substitutions for look-alike letters
    if len(na) == len(nb):
        soft = sum(1 for x, y in zip(na, nb) if x != y and any(x in g and y in g for g in _CONFUSE))
        d -= 0.5 * soft
    return max(0.0, 1.0 - d / max(len(na), len(nb)))


class Visitor:
    def __init__(self, vid, now, gen=0):
        self.vid, self.first_seen, self.last_seen = vid, now, now
        self.gen = gen           # registry generation (a cleared list makes older entries invalid)
        self.codes = {}          # code -> confirmed reads
        self.names = {}          # name as read -> reads
        self.conflicts = 0       # names that disagreed with the code's name
        self.visits, self.visit_start = 1, now
        self.provisional = True  # no code or name yet (counted by being in the zone)
        self.look = None         # clothing colours (for badge-less re-counting only)
        self.emb = None          # re-identification fingerprint (badge-less re-counting only)
        self.pos = None          # last position (tracker coordinates), for short-gap continuity
        self.face = None         # face template (memory only - never saved; face_id.py)
        self.company = None      # company and role printed on the badge (OCR)
        self.role = None
        self.ambiguous = False   # name matched several visitors: waiting for the QR code
        self.merged_into = None

    @property
    def code(self):
        return max(self.codes, key=self.codes.get) if self.codes else None

    @property
    def name(self):
        """Most-read version of the name (misreads become low-count aliases)."""
        if not self.names:
            return None
        return max(self.names, key=lambda n: (self.names[n], -abs(len(norm_name(n)) - 10)))

    def to_dict(self):
        return {"id": self.vid, "code": self.code, "name": self.name, "company": self.company, "role": self.role,
                "aliases": [n for n in self.names if n != self.name],
                "confidence": round(self.confidence, 2), "visits": self.visits,
                "status": ("confirmed" if self.code else "name only" if self.names else "no badge read")
                + (" (ambiguous name)" if self.ambiguous and not self.code else ""),
                "first_seen": time.strftime("%H:%M:%S", time.localtime(self.first_seen)),
                "last_seen": time.strftime("%H:%M:%S", time.localtime(self.last_seen)),
                "conflicts": self.conflicts}

    @property
    def confidence(self):
        return _score(self)


def _score(v):
    """How sure we are this entry is one real, correctly identified person (0..1).
    QR code: 0.9 for the first confirmed read, approaching 0.97 with more. A name that agrees with the
    code adds, a conflicting name subtracts. Name only: 0.5-0.75 by agreeing reads, 0.35 if ambiguous.
    Nothing read: 0.2 (a real visitor, identity unknown)."""
    if v.code:
        reads = v.codes[v.code]
        s = 0.9 + 0.07 * (1 - 0.5 ** (reads - 1))
        if v.names:
            agree = v.names.get(v.name, 0)
            s += 0.02 * min(agree, 2)
        s -= 0.15 * v.conflicts
        if len(v.codes) > 1:
            s -= 0.2                                   # several codes recorded: something is off
        return max(0.05, min(0.99, s))
    if v.names:
        top = v.names[v.name]
        s = 0.5 + 0.08 * min(top - 1, 3)
        return 0.35 if v.ambiguous else min(0.75, s)
    return 0.2


class VisitorRegistry:
    def __init__(self, path=None, zone_m=1.5, dwell_s=1.0, revisit_s=60.0, anon_merge_s=120.0, anon_merge_emb_s=600.0,
                 name_match=0.85, name_margin=0.08, name_conflict=0.6):
        self.path = path
        self.zone_m, self.dwell_s, self.revisit_s, self.anon_merge_s = zone_m, dwell_s, revisit_s, anon_merge_s
        self.anon_merge_emb_s = anon_merge_emb_s
        self.pending_wait_s = 10.0
        self.nobadge_dwell_s = 2.5
        self.settle_s = 3.0
        self.short_gap_s = 10.0      # badge-less visitor seen this recently + plausible position -> same person          # extra wait when a badge-less person looks somewhat like a recent visitor
        self.name_match, self.name_margin, self.name_conflict = name_match, name_margin, name_conflict
        self.visitors = []           # all entries, including merged ones (merged_into set)
        # per tracked person (stored ON the tracker's Person object, so a reused object id can't mix
        # people up): t._visitor, t._zone_s (seconds in the zone), t._zone_t, t._counted (values counted)
        self._lock = threading.Lock()
        self.events = []
        self._active = {}            # visitor id -> last time a visible tracked person was them
        self.generation = 0
        self._save_lock = threading.Lock()
        self._dirty = False
        self._next = 1
        self.load()

    # ------------------------------------------------------------------ public
    def live(self):
        return [v for v in self.visitors if v.merged_into is None]

    def count(self):
        return len(self.live())

    def summary(self):
        with self._lock:
            live = self.live()
            return {"count": len(live),
                    "confirmed": sum(1 for v in live if v.code),
                    "name_only": sum(1 for v in live if not v.code and v.names),
                    "no_badge": sum(1 for v in live if not v.code and not v.names),
                    "visitors": [v.to_dict() for v in sorted(live, key=lambda v: -v.last_seen)],
                    "events": [{"t": time.strftime("%H:%M:%S", time.localtime(t)), "text": x}
                               for t, x in reversed(self.events[-10:])]}

    @staticmethod
    def _root(v):
        for _ in range(100):                             # (a hand-edited file could hold a merge cycle)
            if v is None or v.merged_into is None:
                return v
            v = v.merged_into
        return v

    def visitor_for(self, track):
        v = self._root(getattr(track, "_visitor", None))
        # after "Clear list", tracks may still point at deleted entries: those don't count any more
        return v if v is not None and v.gen == self.generation else None

    def observe(self, track, now=None):
        """Call for every visible tracked person, every time the tracker updates."""
        now = time.time() if now is None else now
        with self._lock:
            self._observe(track, now)

    def merge_tracks(self, keep, drop, now=None):
        """The tracker found two tracks were one person: fold the dropped track's visitor into the kept
        one's (never two different badge codes)."""
        now = time.time() if now is None else now
        with self._lock:
            a, b = self.visitor_for(keep), self.visitor_for(drop)
            if b is None or a is b:
                return
            if a is None:
                keep._visitor = b
                return
            if a.codes and b.codes and not (set(a.codes) & set(b.codes)):
                return                                   # two different badges: really two people
            self._merge(b, a, now)
            self._dirty = True

    def reset(self):
        with self._lock:
            self.visitors, self._next = [], 1
            self._active = {}
            self.generation += 1                          # entries tracks still point at are now invalid
            self._log(time.time(), "list cleared")
            self._dirty = True
        self.save()

    # ------------------------------------------------------------------ core
    def _observe(self, t, now):
        dist = t.dist
        in_zone = dist is not None and dist <= self.zone_m
        last = getattr(t, "_zone_t", now)
        t._zone_s = getattr(t, "_zone_s", 0.0) + (min(now - last, 0.5) if in_zone else 0.0)
        t._zone_t = now
        v = self.visitor_for(t)
        if v is not None and not t.identity:
            fs = self._face_vs(v, t)
            if fs is not None and fs <= FACE_DIFFERENT:
                self._log(now, f"{v.vid}: a different face on this tracked person - deciding again")
                t._visitor, v = None, None
        if v is None and not t.identity and not t.name:
            m = self._face_match(t, now)                  # a known face: them, wherever they stand
            if m is not None:
                self._log(now, f"{m.vid} ({m.name or m.code or 'no badge'}) recognised by face - not counted again")
                t._visitor = v = m
                if m.name and not t.name:
                    t.name = t._face_name = m.name        # show their name (not counted as a badge read)
        code = t.identity                      # confirmed QR code (badge_tracker + identify)
        name = t.name if t.name != getattr(t, "_face_name", None) else None   # confirmed badge name only
        counted = getattr(t, "_counted", None)
        if counted is None:
            counted = t._counted = set()
        # each value counts once per tracked sighting (not once per frame)
        new_code = code if code and ("c", code) not in counted else None
        new_name = name if name and ("n", name) not in counted else None
        if v is None:
            # not a visitor yet: only people in the zone (dwelling, or with a badge read there) count
            if not in_zone or (t._zone_s < self.dwell_s and not code and not name):
                return
            # nothing read yet: a person only counts after nobadge_dwell_s in the zone (a body seen as two
            # boxes, or a passer-by pausing, shouldn't become a visitor in a second)
            if not code and not name and t._zone_s < self.nobadge_dwell_s:
                return
            # the tracker lost them briefly and is waiting for their badge to be re-read ("checking badge"):
            # give the badge up to pending_wait_s before counting them as someone new (no badge read)
            if getattr(t, "pending_identity", None) and not code and not name and t._zone_s < self.pending_wait_s:
                return
            if not code and not name and self._maybe_known(t, now) and t._zone_s < self.nobadge_dwell_s + self.settle_s:
                return            # looks somewhat like a recent badge-less visitor: wait for a steadier fingerprint
            v = self._resolve(t, code, name, now)
        else:
            v = self._update(v, t, new_code, new_name, now)
        if code and ("c", code) not in counted:
            self._absorb_orphans(v, t, now)
        if code:
            counted.add(("c", code))
        if name:
            counted.add(("n", name))
        t._visitor = v
        self._active[v.vid] = now
        self._dirty = True
        if now - v.last_seen > self.revisit_s:
            v.visits += 1                      # came back later: one more visit, not another person
            self._log(now, f"{v.vid} back (visit {v.visits})")
        v.last_seen = now
        if self._learn_face(v, t):
            nv = self._absorb_same_face(v, now)
            if nv is not v:
                t._visitor, v = nv, nv
                t.visitor = nv.vid
        if getattr(t, "hist", None) is not None:
            v.look = t.hist
        kf = getattr(t, "kf", None)
        if kf is not None:
            v.pos = np.array(kf.x[:3], float)         # where they were last (tracker coordinates)
        e = getattr(t, "emb", None)
        if e is not None:
            if v.emb is None:
                v.emb = e
            elif float(v.emb @ e) >= 0.6:                 # learn only from views that look like them
                m = 0.95 * v.emb + 0.05 * e
                v.emb = m / (float(np.linalg.norm(m)) + 1e-9)
        if name:
            for k in ("company", "role"):                # printed under the name on the badge (OCR)
                val = getattr(t, k, None)
                if val and getattr(v, k) != val:
                    setattr(v, k, val)
        t.visitor = v.vid

    @staticmethod
    def _face_vs(v, t):
        """Face similarity of visitor v and tracked person t (both need a ready template), or None."""
        f = getattr(t, "face", None)
        if v.face is None or f is None or not f.ready:
            return None
        return float(v.face.vec @ f.vec)

    def _face_match(self, t, now):
        """The visitor whose face surely matches this person's (>= SAME), not someone else visible now."""
        best = None
        for v in self.live():
            if now - self._active.get(v.vid, -1e9) < 0.5:
                continue
            s = self._face_vs(v, t)
            if s is not None and s >= FACE_SAME and (best is None or s > best[0]):
                best = (s, v)
        return best[1] if best else None

    def _learn_face(self, v, t):
        f = getattr(t, "face", None)
        if f is None or not f.ready or f.n <= getattr(t, "_vface_fed", 0):
            return False
        if v.face is None:
            v.face = FaceTemplate()
            v.face.sum, v.face.n = f.vec * f.n, f.n
        elif float(v.face.vec @ f.vec) >= 0.4:
            v.face.add(f.vec)
        t._vface_fed = f.n
        return True

    def clear_faces(self):
        with self._lock:
            for v in self.visitors:
                v.face = None

    def _new(self, now):
        v = Visitor(f"V{self._next:04d}", now, self.generation)
        self._next += 1
        self.visitors.append(v)
        return v

    def _by_code(self, code):
        return next((v for v in self.live() if code in v.codes), None)

    def _name_candidates(self, name, exclude=None):
        """[(similarity, visitor)] best first, for visitors that have names."""
        out = []
        for v in self.live():
            if v is exclude or not v.names:
                continue
            s = max(name_similarity(name, n) for n in v.names)
            out.append((s, v))
        return sorted(out, key=lambda x: -x[0])

    def _clear_name_match(self, name, exclude=None, code=None):
        """The one visitor this name clearly belongs to, or (None, ambiguous?)."""
        cands = [(s, v) for s, v in self._name_candidates(name, exclude)
                 if not (code and v.codes and code not in v.codes)]       # other code: never the same
        if not cands or cands[0][0] < self.name_match:
            return None, False
        if len(cands) > 1 and cands[1][0] >= cands[0][0] - self.name_margin:
            return None, True                                            # two similar names: wait
        return cands[0][1], False

    def _resolve(self, t, code, name, now):
        """First time this tracked person qualifies: find who they are, or start a new visitor."""
        if code:
            v = self._by_code(code)
            if v is not None:
                self._log(now, f"{v.vid} ({v.name or code}) already scanned - not counted again")
                self._add_name(v, name, now)
                return v
        if name:
            v, ambiguous = self._clear_name_match(name, code=code)
            if v is not None and (not code or not v.codes):
                if code:
                    self._add_code(v, code, now)
                self._add_name(v, name, now)
                self._log(now, f"{v.vid} recognised by name ({v.name})")
                return v
            if ambiguous and not code:
                v = self._new(now)
                v.ambiguous, v.provisional = True, False
                self._add_name(v, name, now)
                self._log(now, f"{v.vid}: name {name} is close to more than one visitor - waiting for the QR code")
                return v
        if not code and not name:
            # no badge read: same clothes as a badge-less visitor seen in the last anon_merge_s -> them
            v = self._anon_match(t, now)
            if v is not None:
                self._log(now, f"{v.vid} back (no badge read; matched by clothes)")
                return v
        v = self._new(now)
        if code:
            self._add_code(v, code, now)
        if name:
            self._add_name(v, name, now)
        v.provisional = not (code or name)
        self._log(now, f"{v.vid} new visitor" + (f": {v.name or ''} {code or ''}".rstrip() if (code or name) else " (no badge read yet)"))
        return v

    def _update(self, v, t, code, name, now):
        """More evidence for a body already linked to visitor v."""
        if code and code not in v.codes:
            other = self._by_code(code)
            if other is not None and other is not v:
                if not v.codes:                          # provisional / name-only entry was this person
                    self._merge(v, other, now)
                    v = other
                else:                                    # this body now shows another code: a different
                    self._log(now, f"{v.vid}: badge {code} belongs to {other.vid} - switched")  # person
                    v = other
            elif v.codes:
                # a second, unknown code for a visitor that already has one: a different person stood in
                v = self._new(now)
                v.provisional = False
                self._add_code(v, code, now)
                self._log(now, f"{v.vid} new visitor: {code} (took over a tracked spot)")
            else:
                self._add_code(v, code, now)
                v.ambiguous = False
                # a name-only entry with the same name was this person - merge it in
                if v.name:
                    self._absorb_name_only(v, v.name, now)
        elif code:
            v.codes[code] += 1                           # the same code read again on a new sighting
        if name:
            self._add_name(v, name, now)
            if v.codes:
                # the code was read first, the name now: a name-only entry with this name was them
                self._absorb_name_only(v, name, now)
            if not v.codes:
                # this entry has no badge code: if the name clearly belongs to someone already on the list,
                # it was them (e.g. came back and the tracker started them fresh) - merge into them
                other, _ = self._clear_name_match(name, exclude=v)
                if other is not None:
                    self._merge(v, other, now)
                    v = other
        return v

    def _absorb_name_only(self, v, name, now):
        """Merge into v a name-only entry (no code) with this name - only when the name clearly points at
        it alone and it isn't someone else standing here right now."""
        cands = [(s, w) for s, w in self._name_candidates(name, exclude=v) if not w.codes]
        if cands and cands[0][0] >= self.name_match and \
                (len(cands) == 1 or cands[1][0] < cands[0][0] - self.name_margin) and \
                now - self._active.get(cands[0][1].vid, -1e9) >= 0.5:
            self._merge(cands[0][1], v, now)

    def _absorb_same_face(self, v, now):
        """Another entry whose face surely matches v's (>= SAME) was this same person: merge it in (never
        two different badge codes, never someone visible right now)."""
        if v.face is None or not v.face.ready:
            return v
        for w in list(self.live()):
            if w is v or w.face is None or not w.face.ready or now - self._active.get(w.vid, -1e9) < 0.5:
                continue
            if v.codes and w.codes and not (set(v.codes) & set(w.codes)):
                continue
            if float(v.face.vec @ w.face.vec) >= FACE_SAME:
                keep, drop = (v, w) if (bool(v.codes), -v.first_seen) >= (bool(w.codes), -w.first_seen) else (w, v)
                self._merge(drop, keep, now)
                if drop is v:
                    return keep
        return v

    def _add_code(self, v, code, now):
        v.codes[code] = v.codes.get(code, 0) + 1
        v.provisional = False

    def _absorb_orphans(self, v, t, now, within_s=60.0):
        """This visitor's badge was just read: badge-less entries from the last minute whose fingerprint
        surely matches (>= 0.75) were this same person before the badge was readable - merge them."""
        emb = getattr(t, "emb", None)
        if emb is None:
            return
        for w in list(self.live()):
            if w is v or w.codes or w.names or w.emb is None or now - w.last_seen > within_s:
                continue
            if now - self._active.get(w.vid, -1e9) < 0.5 and w is not self.visitor_for(t):
                continue                                 # someone else visible is that entry right now
            fs = self._face_vs(w, t)
            if fs is not None and fs <= FACE_DIFFERENT:
                continue
            if float(w.emb @ emb) >= 0.75 or (fs is not None and fs >= FACE_SAME):
                self._merge(w, v, now)

    def _add_name(self, v, name, now):
        if not name:
            return
        known = v.name
        if known and v.code and name_similarity(known, name) < self.name_conflict and \
                not ({norm_name(w) for w in name.split()} <= {norm_name(w) for w in known.split()}):
            v.conflicts += 1                             # the QR code decides; keep the reading as an alias
            self._log(now, f"{v.vid}: name read {name}, but {v.code} is {known} - kept {known}")
        v.names[name] = v.names.get(name, 0) + 1
        v.provisional = False

    def _maybe_known(self, t, now):
        """A recent badge-less visitor this person looks SOMEWHAT like (0.5-0.75): not sure yet either way."""
        e = getattr(t, "emb", None)
        if e is None:
            return False
        for v in self.live():
            if v.code or v.names or v.emb is None or now - v.last_seen > self.anon_merge_emb_s:
                continue
            if now - self._active.get(v.vid, -1e9) < 0.5:
                continue
            fs = self._face_vs(v, t)
            if fs is not None and fs <= FACE_DIFFERENT:
                continue
            if 0.5 <= float(v.emb @ e) < 0.75:
                return True
        return False

    def _anon_match(self, t, now):
        # with a re-identification fingerprint: same person if it surely matches (>= 0.75), within
        # anon_merge_emb_s (10 min)
        emb = getattr(t, "emb", None)
        if emb is not None:
            best = None
            for v in self.live():
                if v.code or v.names or v.emb is None or now - v.last_seen > self.anon_merge_emb_s:
                    continue
                if now - self._active.get(v.vid, -1e9) < 0.5:
                    continue                             # someone else visible is this visitor right now
                s = float(v.emb @ emb)
                fs = self._face_vs(v, t)
                if fs is not None and fs <= FACE_DIFFERENT:
                    continue                             # a different face: someone else, however alike
                ok = s >= 0.75 or (fs is not None and fs >= FACE_SAME)
                # short gap: seen moments ago, the new person is where they could have walked to, and the
                # fingerprint isn't clearly different (close-up / blurred views score low even for the same
                # person)
                kf = getattr(t, "kf", None)
                gap = now - v.last_seen
                # (the bar sits above typical different-people scores, and the walk is a brisk one capped
                # at 1.5 m; clothes colours are not used here - close up they swing too much)
                if not ok and s >= 0.55 and gap <= self.short_gap_s and v.pos is not None and kf is not None:
                    ok = float(np.linalg.norm(np.array(kf.x[:3]) - v.pos)) <= min(1.5, 0.5 + 0.7 * gap)
                if not ok and s >= 0.6 and v.look is not None and getattr(t, "hist", None) is not None:
                    from person_tracker import app_dist
                    d, different = app_dist(v.look, t.hist)
                    ok = not different and d is not None and d < 0.4        # same clothes too
                if ok and (best is None or s > best[0]):
                    best = (s, v)
            if best is not None:
                return best[1]
        look = getattr(t, "hist", None)
        if look is None:
            return None
        from person_tracker import app_dist
        best = None
        for v in self.live():
            if v.code or v.names or v.look is None or now - v.last_seen > self.anon_merge_s:
                continue
            if now - self._active.get(v.vid, -1e9) < 0.5:
                continue                                 # someone else visible is this visitor right now
            d, different = app_dist(v.look, look)
            fs = self._face_vs(v, t)
            if fs is not None and fs <= FACE_DIFFERENT:
                continue
            if d is not None and not different and d < 0.3 and (best is None or d < best[0]):
                best = (d, v)
        return best[1] if best else None

    def _merge(self, src, dst, now):
        """src was the same person as dst: fold its evidence in; the count drops by one."""
        for c, n in src.codes.items():
            dst.codes[c] = dst.codes.get(c, 0) + n
        for nm, n in src.names.items():
            dst.names[nm] = dst.names.get(nm, 0) + n
        dst.first_seen = min(dst.first_seen, src.first_seen)
        dst.conflicts += src.conflicts
        if dst.face is None:
            dst.face = src.face
        dst.company, dst.role = dst.company or src.company, dst.role or src.role
        src.merged_into = dst
        self._log(now, f"{src.vid} was {dst.vid} ({dst.name or dst.code}) - merged")

    def _log(self, now, text):
        self.events.append((now, text))
        self.events = self.events[-50:]

    # ------------------------------------------------------------------ saving
    def save(self):
        """Write the list (atomic: temp file + rename, so a crash never leaves half a file)."""
        if not self.path or not self._dirty:
            return
        with self._lock:
            data = {"next": self._next, "saved": time.time(),
                    "visitors": [{"vid": v.vid, "codes": v.codes, "names": v.names, "conflicts": v.conflicts,
                                  "company": v.company, "role": v.role,
                                  "visits": v.visits, "first_seen": v.first_seen, "last_seen": v.last_seen,
                                  "provisional": v.provisional, "ambiguous": v.ambiguous,
                                  "merged_into": v.merged_into.vid if v.merged_into else None}
                                 for v in self.visitors]}
            self._dirty = False
            self._snap_n = getattr(self, "_snap_n", 0) + 1
            n = self._snap_n
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with self._save_lock:                            # camera thread and "Clear list" may both save
            if n < getattr(self, "_written_n", 0):
                return                                   # a newer snapshot is already on disk
            self._written_n = n
            tmp = f"{self.path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp, self.path)

    def load(self):
        if not self.path or not os.path.exists(self.path):
            return
        try:
            data = json.load(open(self.path))
        except Exception as e:
            print("visitor list unreadable, starting a new one:", e)
            return
        by = {}
        for d in data.get("visitors", []):
            if "vid" not in d:
                continue
            v = Visitor(d["vid"], d.get("first_seen", time.time()), self.generation)
            v.codes, v.names, v.conflicts = d.get("codes") or {}, d.get("names") or {}, d.get("conflicts", 0)
            v.company, v.role = d.get("company"), d.get("role")
            v.visits, v.last_seen = d.get("visits", 1), d.get("last_seen", v.first_seen)
            v.provisional, v.ambiguous = d.get("provisional", False), d.get("ambiguous", False)
            by[v.vid] = (v, d.get("merged_into"))
            self.visitors.append(v)
        for v, m in by.values():
            v.merged_into = by[m][0] if m in by else None
        self._next = data.get("next", len(self.visitors) + 1)

"""Reads the attendee's printed name off a badge crop (offline OCR: PP-OCR via RapidOCR on onnxruntime).

    nr = NameReader()                      # models from models/ocr/, GPU if available
    name, conf, lines = nr.read(badge_bgr, qr_quad=None)

How the name is picked from all text on the badge:
  * OCR every text line (detector + recogniser).
  * Keep "name-like" lines: mostly letters, no digits, confident, not an event / badge-type / job-title
    word (event names, EXPO ONLY, ATTENDEE, CEO, ...), and above the QR code when it is known.
  * The name is the tallest such line plus the line right under it when that line is nearly as tall
    (first name / last name on two lines). Company and title lines are printed smaller.

Company and role (pick_details, nr.read_all): the company is the first line under the name in its column
(not an id, a city / country, an event or badge-type line); the role is a job title if one is printed,
else the badge type from the colour band (Exhibitor, Content Services, Attendee, ...). NameService shows
them once read enough times (spelling slips are voted out), the company only from ~0.85 m in.

Names are text, so they read much further than the QR code (letters ~5-8 mm tall vs 0.86 mm QR
modules), so a name often reads where the QR code no longer does.
"""
import os
import re
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models", "ocr")

# words that are printed on badges but are never part of a person's name
STOP = {
    # events / organisers
    "CES", "CEA", "ROBOBUSINESS", "ROBO", "BUSINESS", "EXPO", "SUMMIT", "CONFERENCE", "WORLD",
    "SHOW", "LAS", "VEGAS", "CTA", "CONSUMER", "TECHNOLOGY", "ASSOCIATION", "INNOVATION", "AWARDS",
    "INNOVATORS", "INNOVATOR", "SHOWUP", "SCANNER",                     # event banner slogan
    # badge types / access
    "ONLY", "ATTENDEE", "EXHIBITOR", "EXHIBIT", "MEDIA", "PRESS", "SPEAKER", "STAFF", "VIP", "BADGE",
    "ACCESS", "PASS", "VISITOR", "GUEST", "ALL", "FULL", "DAY", "HALL", "BOOTH", "INDUSTRY", "BUYER",
    "DELEGATE", "SPONSOR", "PARTNER", "ANALYST", "STUDENT", "CONTRACTOR", "SECURITY", "VOLUNTEER",
    "ORGANIZER", "ADMIT", "ONE", "REGISTRATION", "MEMBER", "PREMIUM", "PLATINUM", "GOLD", "SILVER",
    "SUITES", "SUITE", "EVENT", "NOT", "TRANSFERABLE", "VALID", "PHOTO", "ID", "REQUIRED",
    # job titles
    "CEO", "CTO", "CFO", "COO", "CMO", "CIO", "VP", "SVP", "EVP", "PRESIDENT", "FOUNDER", "COFOUNDER",
    "CO-FOUNDER", "DIRECTOR", "MANAGER", "ENGINEER", "ADVISOR", "ADVISER", "OWNER",
    "CONSULTANT", "SALES", "MARKETING", "HEAD", "LEAD", "SENIOR", "PRINCIPAL", "CHIEF", "OFFICER",
    "EXECUTIVE", "SCIENTIST", "RESEARCHER", "PROFESSOR", "DEVELOPER", "DESIGNER", "ARCHITECT",
    "SPECIALIST", "COORDINATOR", "ASSOCIATE", "INTERN", "EDITOR", "REPORTER", "WRITER",
    # company / place words
    "UNIVERSITY", "COLLEGE", "INSTITUTE", "INC", "LLC", "LTD", "CORP", "CORPORATION", "COMPANY", "CO",
    "GROUP", "TECHNOLOGIES", "TECHNOLOGY", "SYSTEMS", "SOLUTIONS", "LABS", "LAB", "ROBOTICS", "GMBH",
    "USA", "UNITED", "STATES", "CHINA", "JAPAN", "KOREA", "CANADA", "GERMANY", "FRANCE", "KINGDOM",
}
# letters of any script (Latin, accented, CJK, Hangul, Cyrillic, ...), plus ' . - and spaces; no digits
_NAMECH = re.compile(r"^[^\W\d_](?:[^\W\d_]|['’.\- ])*$")


def _stop_word(w):
    """A badge word that is never a name. Also catches a logo mark read as a letter stuck to the word
    ('©CES' -> 'OCES', 'CCES')."""
    w = w.strip("'’.")
    if w in STOP or (len(w) >= 3 and w[0] in "OCGQ@©" and w[1:] in STOP):
        return True
    # a cut-off piece of a long badge word ('ONSOR' from SPONSOR, 'XHIBITOR' from EXHIBITOR)
    if len(w) >= 4 and any(len(s) >= 6 and w in s and len(w) >= len(s) - 3 for s in STOP):
        return True
    # a long badge / event word with one letter misread ('SPONSOP', 'ATTENDEF'); only these words, so a
    # real name one letter from a place or title word (FRANCES / FRANCE) is never dropped
    return len(w) >= 6 and any(abs(len(s) - len(w)) <= 1 and _one_edit(w, s) for s in _FUZZY_STOP)


def _one_edit(a, b):
    """a and b differ by one letter: changed, missing or extra ('INOWATORS' / 'INNOVATORS' is two -
    a missing N and V->W - so long words get two)."""
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[m] <= (2 if min(n, m) >= 9 else 1)


_FUZZY_STOP = {"SPONSOR", "ATTENDEE", "EXHIBITOR", "EXHIBIT", "SPEAKER", "VISITOR", "DELEGATE", "ANALYST",
               "STUDENT", "CONTRACTOR", "SECURITY", "VOLUNTEER", "ORGANIZER", "REGISTRATION", "PREMIUM",
               "PLATINUM", "INDUSTRY", "ROBOBUSINESS", "BUSINESS", "CONFERENCE", "INNOVATORS", "INNOVATION",
               "CONSUMER", "ASSOCIATION", "TRANSFERABLE", "REQUIRED", "ACCESS", "SHOWUP"}


def _clean(t):
    return re.sub(r"\s+", " ", t.strip().strip(".,:;|_-*•·")).strip()


def name_like(text, score, min_score=0.8):
    if "..." in text or "…" in text:                     # truncated / partly read text
        return False
    t = _clean(text)
    if score < min_score or len(t.replace(" ", "")) < 2 or not _NAMECH.match(t):
        return False
    words = re.split(r"[ \-]", t.upper())
    if any(_stop_word(w) for w in words if w):
        return False
    if "BUSINESS" in t.upper() or "ROBO" in t.upper():
        return False
    return len(words) <= 4


def _ring_bg(gray, box):
    """Median brightness of a thin ring just outside a text box: the background the text is printed on."""
    x1, y1 = np.floor(box.min(0)).astype(int)
    x2, y2 = np.ceil(box.max(0)).astype(int)
    H, W = gray.shape[:2]
    m = max(2, int(0.25 * (y2 - y1)))
    X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)
    if X2 <= X1 or Y2 <= Y1:
        return None
    ring = np.ones((Y2 - Y1, X2 - X1), bool)
    ring[max(0, y1 - Y1):max(0, y2 - Y1), max(0, x1 - X1):max(0, x2 - X1)] = False
    r = gray[Y1:Y2, X1:X2][ring]
    return float(np.median(r)) if r.size else None


def pick_name(lines, qr_box=None, img=None):
    name, conf, _ = _pick(lines, qr_box, img)
    return name, conf


def _pick(lines, qr_box=None, img=None):
    """lines: [(text, score, box 4x2)] in crop coords -> (name, conf) or (None, 0).
    qr_box: (x1, y1, x2, y2) of the badge's QR code in crop coords (optional): text on the code is
    ignored (its square corner marks read like 'O', 'OO', 'ORO'). The name can be above or below it.
    img: the crop (optional): text on a dark banner is skipped - a line whose background is much darker
    than the card's white (the brightest background behind any line on this badge; not the brightest
    pixel of the crop, which can be a ceiling light behind the badge).

    The name is the TOP line among the big name-like lines (within 75% of the tallest): on badges the
    name comes first and the company / country under it, and a company can be printed as big as the
    name. A last name on the next line is added when it is close below, aligned, and not much smaller
    (a name already on one line with 2+ words only takes a line that is nearly as tall)."""
    cand = []
    bgs = [None] * len(lines)
    if img is not None and img.size and len(lines) >= 2:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        bgs = [_ring_bg(gray, np.asarray(b, np.float32).reshape(4, 2)) for _, _, b in lines]
    card = max((v for v in bgs if v is not None), default=None)
    cw = img.shape[1] if img is not None and img.size else None
    for (text, score, box), bg in zip(lines, bgs):
        box = np.asarray(box, np.float32).reshape(4, 2)
        if cw is not None and (box[:, 0].min() <= 1 or box[:, 0].max() >= cw - 2):
            continue                                   # runs into the side of the crop: probably cut off
        if card is not None and bg is not None and bg < 0.65 * card:
            continue                                   # light text on a dark banner, not the name
        h = float(np.linalg.norm(box[3] - box[0]) + np.linalg.norm(box[2] - box[1])) / 2
        cy, cx = float(box[:, 1].mean()), float(box[:, 0].mean())
        if qr_box is not None and qr_box[0] <= cx <= qr_box[2] and qr_box[1] <= cy <= qr_box[3]:
            continue                                   # 'text' on the QR code itself
        if name_like(text, score):
            cand.append({"t": _clean(text), "s": float(score), "h": h, "cy": cy, "cx": cx,
                         "w": float(np.ptp(box[:, 0])), "y2": float(box[:, 1].max())})
    if not cand:
        return None, 0.0, []
    hmax = max(c["h"] for c in cand)
    first = min((c for c in cand if c["h"] >= 0.75 * hmax), key=lambda c: c["cy"])
    picked = [first]
    below = sorted((c for c in cand if c["cy"] > first["cy"]), key=lambda c: c["cy"])
    if below:
        c = below[0]
        need = 0.9 if len(first["t"].split()) >= 2 else 0.6
        # a full name (2+ words) only takes a short surname line, never a 3-word company line
        short = len(first["t"].split()) < 2 or len(c["t"].split()) <= 2
        if (short and c["h"] >= need * first["h"] and c["h"] <= 1.4 * first["h"]
                and c["cy"] - first["cy"] <= 2.2 * max(first["h"], c["h"])
                and abs(c["cx"] - first["cx"]) <= 0.5 * max(first["w"], c["w"]) + first["h"]):
            picked.append(c)
    name = " ".join(c["t"] for c in picked).upper()
    return name, float(min(c["s"] for c in picked)), picked


# ---- company and role (the lines printed under the name)
# badge types, as printed on the badge's colour band (CES: EXHIBITOR, CONTENT SERVICES, ...) - the role
# when no job title is printed
BADGE_TYPES = ["CONTENT SERVICES", "EXPO ONLY", "ALL ACCESS", "EXHIBITOR", "ATTENDEE", "MEDIA", "PRESS",
               "SPEAKER", "STAFF", "VIP", "INDUSTRY", "DELEGATE", "SPONSOR", "BUYER", "ANALYST", "STUDENT",
               "CONTRACTOR", "SECURITY", "VOLUNTEER", "ORGANIZER", "GUEST", "VISITOR", "INVESTOR", "PARTNER"]
_ACCESS = {"EXPO ONLY", "ALL ACCESS"}               # access levels: the role only when nothing else is printed
# words that make a line a job title
TITLE_WORDS = {"CEO", "CTO", "CFO", "COO", "CMO", "CIO", "CRO", "CPO", "VP", "SVP", "EVP", "AVP", "PRESIDENT",
               "FOUNDER", "COFOUNDER", "CO-FOUNDER", "DIRECTOR", "MANAGER", "ENGINEER", "ADVISOR", "ADVISER",
               "OWNER", "CONSULTANT", "HEAD", "LEAD", "SENIOR", "SR", "PRINCIPAL", "CHIEF", "OFFICER",
               "EXECUTIVE", "SCIENTIST", "RESEARCHER", "PROFESSOR", "DEVELOPER", "DESIGNER", "ARCHITECT",
               "SPECIALIST", "COORDINATOR", "ASSOCIATE", "INTERN", "EDITOR", "REPORTER", "WRITER", "PARTNER",
               "CHAIRMAN", "CHAIR", "ANALYST", "STRATEGIST", "PRODUCER", "JOURNALIST", "REPRESENTATIVE",
               "ACCOUNT", "GM", "MD", "SUPERVISOR", "TECHNICIAN", "ADMINISTRATOR", "PROGRAMMER", "BUYER",
               "PURCHASING", "PROCUREMENT", "STUDENT", "OPERATIONS", "BUSINESS DEVELOPMENT"}
COUNTRIES = {"USA", "US", "UNITED STATES", "CANADA", "MEXICO", "CHINA", "JAPAN", "KOREA", "SOUTH KOREA",
             "TAIWAN", "HONG KONG", "SINGAPORE", "INDIA", "GERMANY", "FRANCE", "ITALY", "SPAIN", "NETHERLANDS",
             "BELGIUM", "SWITZERLAND", "AUSTRIA", "SWEDEN", "NORWAY", "DENMARK", "FINLAND", "POLAND", "ISRAEL",
             "UNITED KINGDOM", "UK", "ENGLAND", "IRELAND", "AUSTRALIA", "NEW ZEALAND", "BRAZIL", "TURKEY",
             "UAE", "UNITED ARAB EMIRATES", "SAUDI ARABIA", "VIETNAM", "THAILAND", "MALAYSIA", "INDONESIA",
             "PHILIPPINES", "PORTUGAL", "CZECH REPUBLIC", "UKRAINE", "ESTONIA", "LITHUANIA", "CHILE", "ARGENTINA",
             "COLOMBIA", "SOUTH AFRICA", "EGYPT", "NIGERIA", "KENYA", "LUXEMBOURG", "HUNGARY", "ROMANIA", "GREECE"}
# event / badge words: a line made mostly of these is not a company ('EXPO PASS ATTENDEE', 'NOT VALID ...')
_EVENT = {w for w in STOP} - {"INC", "LLC", "LTD", "CORP", "CORPORATION", "COMPANY", "CO", "GROUP", "TECHNOLOGIES",
                              "TECHNOLOGY", "SYSTEMS", "SOLUTIONS", "LABS", "LAB", "ROBOTICS", "GMBH", "UNIVERSITY",
                              "COLLEGE", "INSTITUTE", "SECURITY", "ALL", "ONE", "WORLD", "UNITED", "INDUSTRY",
                              "HEAD", "LEAD", "PARTNER", "BUSINESS", "INNOVATION", "CONSUMER"} | {"SPECIMEN", "ENTRY", "PRINT", "TEST"}


def _words(t):
    return [w for w in re.split(r"[^\w&+'-]+", t.upper()) if w]


def _event_word(w):
    """A badge / event word, also two run together by the OCR ('EXPOPASS')."""
    ev = STOP | _EVENT
    return w in ev or any(w[:i] in ev and w[i:] in ev for i in range(2, len(w) - 1))


def badge_type(text):
    """The badge type printed in this line ('Exhibitor', 'Content Services'), or None. Short lines only;
    one misread letter is fine ('EXHIBITO', 'ATTENDEF')."""
    ws = _words(text)
    if not ws or len(ws) > 4:
        return None
    t = " ".join(ws)
    for bt in BADGE_TYPES:
        if " " in bt:
            if bt in t or t.replace(" ", "") == bt.replace(" ", "") or \
                    (len(t) >= 9 and abs(len(t) - len(bt)) <= 2 and _one_edit(t, bt)):
                return bt.title()
        else:
            hit = [w for w in ws if w == bt or (len(w) >= 6 and len(bt) >= 6 and abs(len(w) - len(bt)) <= 1
                                                and _one_edit(w, bt))]
            # every other word is a badge / event word too ('EXPO PASS ATTENDEE'); 'ACME SECURITY' is a company
            if hit and all(w in hit or _event_word(w) or w.isdigit() for w in ws):
                return bt.title()
    return None


def is_title(text):
    t = " ".join(_words(text))
    ws = set(t.split())
    return bool(ws & TITLE_WORDS) or any(" " in k and k in t for k in TITLE_WORDS) or " OF " in f" {t} " and \
        bool(ws & {"HEAD", "VP", "DIRECTOR"})


def is_place(text):
    """'BUSAN, SOUTH KOREA', 'PORTLAND, OR', 'AUSTIN TX', 'GERMANY'."""
    t = text.upper().strip()
    if re.search(r"[,.]\s*[A-Z]{2}$", t) or re.search(r"\s[A-Z]{2}$", t) and len(t.split()) <= 3 and "," not in t \
            and t.split()[-1] in _US_STATES:
        return True
    tail = " ".join(_words(t))
    return any(tail == c or tail.endswith(" " + c) for c in COUNTRIES)


_US_STATES = {"AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY",
              "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND",
              "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC"}


def _code_like(text):
    """An id / code line: '123456', 'AB-12', 'A1B2C3D4'."""
    t = text.strip()
    letters = sum(ch.isalpha() for ch in t)
    digits = sum(ch.isdigit() for ch in t)
    return digits >= 2 and (letters <= 1 or (" " not in t and digits >= 0.3 * (letters + digits)))


def pick_details(lines, picked, qr_box=None, img=None, min_score=0.85):
    """Company and role from the lines around the name (picked: the name's lines from _pick).
    -> {"company": str or None, "role": str or None, "company_px": letter height of the company line}

      * company: the first line under the name (within ~4 name heights, not much smaller than a third of
        the name), skipping ids, places ('BUSAN, SOUTH KOREA'), event / badge-type lines, job titles,
        text on the QR code and light text on a dark band;
      * role: a job-title line ('VP OF SALES', 'SENIOR ENGINEER') under the name if one is printed,
        otherwise the badge type from the colour band ('Exhibitor', 'Content Services', 'Attendee')."""
    out = {"company": None, "role": None}
    if not picked:
        return out
    out["company_px"] = None
    gray = None
    if img is not None and img.size:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    rows = []
    for text, score, box in lines:
        box = np.asarray(box, np.float32).reshape(4, 2)
        cy, cx = float(box[:, 1].mean()), float(box[:, 0].mean())
        if qr_box is not None and qr_box[0] <= cx <= qr_box[2] and qr_box[1] <= cy <= qr_box[3]:
            continue
        t = _clean(text)
        if "..." in text or "…" in text or sum(ch.isalpha() for ch in t) < 2:
            continue
        h = float(np.linalg.norm(box[3] - box[0]) + np.linalg.norm(box[2] - box[1])) / 2
        rows.append({"t": t, "s": float(score), "h": h, "cy": cy, "cx": cx, "w": float(np.ptp(box[:, 0])),
                     "bg": _ring_bg(gray, box) if gray is not None else None})
    card = max((r["bg"] for r in rows if r["bg"] is not None), default=None)
    names = {c["t"].upper() for c in picked}
    hn = max(c["h"] for c in picked)
    bottom = max(c["y2"] for c in picked)
    ncx = float(np.mean([c["cx"] for c in picked]))
    nw = max(c["w"] for c in picked)
    types = []
    title = None
    company = None
    for r in sorted(rows, key=lambda r: r["cy"]):
        if r["t"].upper() in names or r["s"] < min_score:
            continue
        bt = badge_type(r["t"])
        if bt:
            types.append(bt)
            continue
        if r["cy"] <= bottom or _code_like(r["t"]) or is_place(r["t"]):
            continue                                  # above the name (event banner), an id, a city / country
        if r["cy"] - bottom > 4.5 * hn or r["h"] < 0.3 * hn or r["h"] > 1.2 * hn:
            continue                                  # far below (the colour band area), fine print, or bigger
                                                      # than the name (not this badge's company line)
        if abs(r["cx"] - ncx) > 0.6 * max(nw, r["w"]) + hn:
            continue                                  # not in the name's column (another badge, a sign)
        if card is not None and r["bg"] is not None and r["bg"] < 0.65 * card:
            continue                                  # light text on a dark band
        ws = _words(r["t"])
        if sum(1 for w in ws if w in _EVENT) * 2 >= len(ws):
            continue                                  # event / badge words ('NOT VALID FOR ENTRY')
        if is_title(r["t"]):
            title = title or r["t"]
        elif company is None:
            company = r["t"]
            out["company_px"] = r["h"]                # letter height: small, far-away text is less sure
    out["company"] = company
    # a role (Sponsor, Exhibitor) before an access level (Expo Only); else the lowest band
    roles = [t for t in types if t.upper() not in _ACCESS]
    out["role"] = title or (roles[-1] if roles else types[-1] if types else None)
    return out


def _find_qr(bgr):
    """Corners of the badge's QR code (zxing finds it even when it can't decode it), or None."""
    try:
        import zxingcpp
        for r in zxingcpp.read_barcodes(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), formats=zxingcpp.BarcodeFormat.QRCode,
                                        return_errors=True):
            p = r.position
            return np.array([[p.top_left.x, p.top_left.y], [p.top_right.x, p.top_right.y],
                             [p.bottom_right.x, p.bottom_right.y], [p.bottom_left.x, p.bottom_left.y]], np.float32)
    except Exception:
        pass
    return None


def _no_spin():
    """OCR sessions: don't busy-wait between runs (spinning threads would take CPU from the camera loop)."""
    try:
        from rapidocr.inference_engine.onnxruntime import main as m
        cls = next(v for v in vars(m).values() if isinstance(v, type) and hasattr(v, "_init_sess_opts"))
        if getattr(cls, "_no_spin", False):
            return
        orig = cls._init_sess_opts

        def init(cfg, _orig=orig):
            so = _orig(cfg)
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            return so
        cls._init_sess_opts, cls._no_spin = staticmethod(init), True
    except Exception as e:
        print("name OCR: could not turn off thread spinning:", e)


def _cuda_ok():
    """True only if onnxruntime can really run on an NVIDIA GPU (driver loaded, CUDA libs found)."""
    try:
        import onnxruntime as ort
        if "CUDAExecutionProvider" not in ort.get_available_providers() or not os.path.exists("/dev/nvidia0"):
            return False
        try:
            ort.preload_dlls()          # CUDA/cuDNN from the pip nvidia-* packages
        except Exception:
            pass
        return True
    except Exception:
        return False


class NameReader:
    """OCR engine wrapper. read() is thread-safe (one call at a time)."""

    def __init__(self, size="small", gpu=True, threads=4, det_side=640, model_dir=MODEL_DIR):
        from rapidocr import RapidOCR
        _no_spin()
        cuda = gpu and _cuda_ok()
        params = {"Global.log_level": "error", "Global.use_cls": False,
                  "EngineConfig.onnxruntime.use_cuda": cuda,
                  # a few threads only: OCR runs beside the camera loop and the detectors
                  "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                  "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                  "Det.limit_side_len": det_side}
        det = os.path.join(model_dir, f"PP-OCRv6_det_{size}.onnx")
        rec = os.path.join(model_dir, f"PP-OCRv6_rec_{size}.onnx")
        if os.path.exists(det) and os.path.exists(rec):
            params.update({"Det.model_path": det, "Rec.model_path": rec})
        self.engine = RapidOCR(params=params)
        self.device = "GPU" if cuda else "CPU"
        self._lock = threading.Lock()
        self.ms = 0.0

    def ocr(self, bgr):
        with self._lock:
            t = time.perf_counter()
            r = self.engine(bgr)
            self.ms = (time.perf_counter() - t) * 1000
        if r is None or r.txts is None:
            return []
        return list(zip(r.txts, r.scores, r.boxes))

    def read(self, bgr, qr_quad=None):
        """bgr: badge crop. qr_quad: QR corners in crop coords if the code was read; otherwise the code is
        located here (even an unreadable one) so its pattern isn't taken for text."""
        name, conf, lines, _ = self.read_all(bgr, qr_quad)
        return name, conf, lines

    def read_all(self, bgr, qr_quad=None):
        """read() plus the company and role: -> (name, conf, lines, {"company", "role"})."""
        none = {"company": None, "role": None}
        if bgr is None or bgr.size == 0 or min(bgr.shape[:2]) < 24:
            return None, 0.0, [], none
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        lines = self.ocr(bgr)
        if qr_quad is None:
            qr_quad = _find_qr(bgr)
        qr_box = None
        if qr_quad is not None:
            q = np.asarray(qr_quad, np.float32).reshape(-1, 2)
            w, h = float(np.ptp(q[:, 0])), float(np.ptp(q[:, 1]))
            # a QR code is square and a small part of the badge; anything else is a bad location
            if w > 0 and h > 0 and 0.6 < w / h < 1.6 and w * h < 0.5 * bgr.shape[0] * bgr.shape[1]:
                m = 0.12 * max(w, h)                     # the quiet zone around it too
                qr_box = (q[:, 0].min() - m, q[:, 1].min() - m, q[:, 0].max() + m, q[:, 1].max() + m)
        name, conf, picked = _pick(lines, qr_box, bgr)
        if name is None and lines:
            # a badge with text but no readable name: it may be out of focus (held close to the camera) -
            # read again sharpened, gently then harder
            for amount, sigma in ((1.0, 1.5), (2.0, 2.0)):
                sharp = cv2.addWeighted(bgr, 1 + amount, cv2.GaussianBlur(bgr, (0, 0), sigma), -amount, 0)
                lines2 = self.ocr(sharp)
                name, conf, picked = _pick(lines2, qr_box, sharp)
                if name and conf >= 0.97:                # sharpening also sharpens misreads: only sure reads
                    return name, conf, lines2, pick_details(lines2, picked, qr_box, sharp)
            return None, 0.0, lines, none
        return name, conf, lines, pick_details(lines, picked, qr_box, bgr)


class NameVoter:
    """Per-badge votes over several reads; a name is confirmed when it was read `need` times."""

    def __init__(self, need=2):
        self.need, self.votes = need, {}

    def add(self, name, conf):
        if name:
            v = self.votes.setdefault(name, [0, 0.0])
            v[0] += 1
            v[1] = max(v[1], conf)

    def best(self):
        if not self.votes:
            return None, 0
        name, (n, _) = max(self.votes.items(), key=lambda kv: (kv[1][0], kv[1][1]))
        return name, n

    def confirmed(self):
        name, n = self.best()
        return name if n >= self.need else None


def _bbox(quad):
    q = np.asarray(quad)
    return float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _turn_up(img, angle):
    """img turned by angle degrees (counter-clockwise), canvas grown to fit, white around."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), borderValue=(255, 255, 255))


def _vote(groups, text, w=1.0):
    """groups: [{spelling: votes, None: reads}] - readings of one field; a reading joins the group it is a slip of
    (same letters ignoring spaces / punctuation, or one letter off: 'ACMEROBOTICZ' / 'ACME ROBOTICS')."""
    import difflib
    key = re.sub(r"[\W_]", "", text.upper())
    for g in groups:
        k2 = re.sub(r"[\W_]", "", next(iter(g)).upper())
        if key == k2 or (min(len(key), len(k2)) >= 5 and difflib.SequenceMatcher(None, key, k2).ratio() >= 0.75):
            g[text] = g.get(text, 0) + w
            g[None] = g.get(None, 0) + 1                  # reads in this group
            return
    groups.append({text: w, None: 1})


class NameService:
    """Reads badge names in a background thread so the camera loop never waits for OCR.

    Every frame: svc.step(color, badges, qr_quad) with the frame's badges [(quad, dist, ...)] and the QR
    corners read THIS frame (or None), then svc.name_for(quad) -> confirmed name of that badge or None.

      * Each badge is followed by its box (IoU). A badge that was out of sight for more than `gap_s`
        is a new badge: its name state starts over (someone else may have stepped into the spot).
      * A name is shown after `need` agreeing reads in a row. A confirmed badge is re-read every
        `recheck_s`; a read that disagrees hides the name at once (never show a possibly wrong name)
        and the badge is re-read quickly: an agreeing read restores it, `need` agreeing reads of a new
        name replace it.
      * Unreadable badges back off (0.3 s, doubling to 3 s); badges beyond `max_dist` are skipped.
    """

    def __init__(self, reader=None, need=2, hold_s=2.0, recheck_s=3.0, gap_s=0.4, min_iou=0.3, margin=0.06,
                 max_dist=1.3, extra_reads=6, company_dist=0.85, **kw):
        self.reader = reader or NameReader(**kw)
        self.need, self.hold_s, self.recheck_s, self.gap_s = need, hold_s, recheck_s, gap_s
        self.min_iou, self.margin, self.max_dist = min_iou, margin, max_dist
        self.extra_reads = extra_reads                 # quick re-reads after the name, for company / role
        self.company_dist = company_dist               # company read only this close (smaller print than names)
        self.tracks = []
        self._job, self._done, self._running = None, [], False
        self._lock, self._ev = threading.Lock(), threading.Event()
        self.reads = 0
        threading.Thread(target=self._loop, daemon=True).start()

    # ---- background OCR
    def _loop(self):
        while True:
            self._ev.wait()
            self._ev.clear()
            with self._lock:
                job, self._job = self._job, None
                self._running = job is not None
            if job is None:
                continue
            crop, track, qr, tilt = job
            try:
                if tilt:
                    # found by the tilt check at a coarse angle (45 deg steps): the text can still be ~30 deg
                    # off upright - read it turned by the angle and +-30 deg, keep the surest reading
                    best = (None, 0.0, None)
                    for a in (tilt, tilt - 30, tilt + 30):
                        n_, c_, _, d_ = self.reader.read_all(_turn_up(crop, a))
                        if n_ and c_ > best[1]:
                            best = (n_, c_, d_)
                        if best[1] >= 0.9:
                            break                           # a sure reading: no need to try the other angles
                    name, conf, details = best
                else:
                    name, conf, _, details = self.reader.read_all(crop, qr)
            except Exception as e:             # never kill the thread
                print("name OCR:", e)
                name, conf, details = None, 0.0, None
            with self._lock:
                self._done.append((track, name, conf, details))
                self._running = False
                self.reads += 1

    @property
    def busy(self):
        with self._lock:
            return self._job is not None or self._running

    # ---- per frame (camera loop)
    def _new_track(self, box, dist, now):
        return {"box": box, "dist": dist, "last_seen": now, "last_try": 0.0, "name": None, "doubt": False,
                "cand": None, "streak": 0, "fails": 0, "missed": 0, "details": {}, "extra": 0}

    @staticmethod
    def _reset(t):
        t.update(name=None, doubt=False, cand=None, streak=0, fails=0, last_try=0.0, details={}, extra=0)

    def _track(self, box, now=None):
        best = max(((_iou(t["box"], box), t) for t in self.tracks), default=(0, None), key=lambda x: x[0])
        return best[1] if best[0] >= self.min_iou else None

    def _result(self, t, name, details=None):
        if not name:
            t["fails"] += 1
            return
        t["fails"] = 0
        if details:                                    # company / role votes, kept with the name they came with
            votes = t["details"].setdefault(name, {"company": [], "role": []})
            for k in ("company", "role"):
                if k == "company" and t["dist"] is not None and t["dist"] > self.company_dist:
                    continue                           # small print beyond ~0.85 m: misreads repeat, wait
                if details.get(k):
                    # a far read (small letters) counts less: close reads settle the spelling
                    px = details.get(k + "_px")
                    _vote(votes[k], details[k], 1.0 if px is None else min(1.0, px / 14.0))
        if name == t["name"]:                          # confirmed again
            t["doubt"], t["cand"], t["streak"] = False, None, 0
            return
        if t["name"] is not None:
            t["doubt"] = True                          # disagrees: hide the name until settled
        if name == t["cand"]:
            t["streak"] += 1
        else:
            t["cand"], t["streak"] = name, 1
        if t["streak"] >= self.need:                   # `need` agreeing reads in a row
            t["name"], t["doubt"], t["cand"], t["streak"] = name, False, None, 0

    def step(self, color, badges, qr_quad=None, now=None, tilt=None):
        """tilt: the angle (deg) the badges were found at by the tilt check (tilt.py): the crop is turned
        upright by it before reading, since text OCR needs upright text."""
        now = time.time() if now is None else now
        with self._lock:
            done, self._done = self._done, []
            idle = self._job is None and not self._running
        self.tracks = [t for t in self.tracks if now - t["last_seen"] <= self.hold_s]
        seen = []
        for b in badges:                                   # follow badges
            box = _bbox(b[0])
            t = self._track(box)
            if t is None:
                t = self._new_track(box, b[1], now)
                self.tracks.append(t)
            elif now - t["last_seen"] > self.gap_s and t["missed"] >= 3:
                self._reset(t)                             # gone for a while: maybe someone else now
            t.update(box=box, last_seen=now, dist=b[1], missed=0)
            seen.append(t)
        for t in self.tracks:                              # frames missed (a slow frame rate is no gap)
            if not any(t is u for u in seen):
                t["missed"] += 1
        for t, name, conf, details in done:                # results -> the track they were read for
            if any(t is u for u in self.tracks):
                self._result(t, name, details)
        if not idle or not badges or color is None:
            return
        live = [t for t in self.tracks if t["last_seen"] == now
                and (t["dist"] is None or t["dist"] <= self.max_dist)]

        def wait(t):
            if t["name"] is not None and not t["doubt"]:
                # name confirmed: a few quick extra reads until the company and role are settled too
                if t["extra"] < self.extra_reads and not all(self._details(t).values()) and \
                        (t["dist"] is None or t["dist"] <= self.company_dist):
                    return 0.3
                return self.recheck_s
            return min(3.0, 0.3 * 2 ** min(t["fails"], 4))
        due = [t for t in live if now - t["last_try"] >= wait(t)]
        if not due:
            return
        # unnamed / doubtful first, then nearest
        t = min(due, key=lambda t: (t["name"] is not None and not t["doubt"], t["dist"] if t["dist"] else 9.0))
        x1, y1, x2, y2 = t["box"]
        H, W = color.shape[:2]
        mx, my = self.margin * (x2 - x1), self.margin * (y2 - y1)
        X1, Y1, X2, Y2 = int(max(0, x1 - mx)), int(max(0, y1 - my)), int(min(W, x2 + mx)), int(min(H, y2 + my))
        if X2 - X1 < 24 or Y2 - Y1 < 24:
            return
        qr_local = None
        if qr_quad is not None:
            q = np.asarray(qr_quad, np.float32).reshape(-1, 2)
            c = q.mean(axis=0)
            qa = float(np.ptp(q[:, 0]) * np.ptp(q[:, 1]))
            # real QR corners only: a whole-badge quad (from the slow decoders) would hide every line
            if X1 <= c[0] <= X2 and Y1 <= c[1] <= Y2 and qa < 0.5 * (x2 - x1) * (y2 - y1):
                qr_local = q - [X1, Y1]
        t["last_try"] = now
        if t["name"] is not None and not t["doubt"]:
            t["extra"] += 1
        with self._lock:
            self._job = (color[Y1:Y2, X1:X2].copy(), t, None if tilt else qr_local, tilt)
        self._ev.set()

    def name_for(self, quad):
        t = self._track(_bbox(quad))
        return t["name"] if t is not None and not t["doubt"] else None

    def details_for(self, quad):
        t = self._track(_bbox(quad))
        if t is None or t["doubt"] or not t["name"]:
            return {"company": None, "role": None}
        return self._details(t)

    def _details(self, t):
        """{"company", "role"} of the badge whose name is shown (None values when not read yet). A value is
        shown once read `need` times (company: one more); slightly different spellings count together."""
        out = {"company": None, "role": None}
        votes = t["details"].get(t["name"]) or {}
        for k in out:
            groups = votes.get(k) or []
            if groups:
                g = max(groups, key=lambda g: g[None])
                if g[None] >= self.need + (k == "company"):
                    # read enough times (spelling slips count together; free text needs one read more than a
                    # badge type). Shown: the spelling that agrees best with all the reads (close reads weigh
                    # more) - a one-off slip ('ACNE') loses to what the other reads agree on
                    import difflib
                    sp = [x for x in g if x is not None]
                    out[k] = max(sp, key=lambda x: (round(sum(g[y] * difflib.SequenceMatcher(None, x, y).ratio()
                                                               for y in sp), 3), x.count(" ")))
        return out

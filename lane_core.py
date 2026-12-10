"""Lane detection pipeline used by the dashboard (Stages 1-5 combined)."""
import platform

def _skip_wmi(*args):
    raise OSError("WMI skipped")

platform._wmi_query = _skip_wmi

import cv2, numpy as np, onnxruntime as ort

MODEL_PATH = "YOLOP/weights/yolop-640-640.onnx"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
_sess = None

def get_session():
    global _sess
    if _sess is None:
        _sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    return _sess

# ---------- Adaptive lighting enhancement ----------
def gamma(img, g=0.5):
    table = (((np.arange(256) / 255.0) ** g) * 255).astype(np.uint8)
    return cv2.LUT(img, table)

def denoise(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 7, 7, 5, 15)

def noise_sigma(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    h, w = g.shape
    return np.sum(np.abs(cv2.filter2D(g, -1, k)[1:-1, 1:-1])) * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2))

BRIGHT_LIMIT = 80    # mean gray above this = enough light
NOISE_LIMIT = 1.5    # noise sigma above this = denoise instead of gamma

def adaptive_enhance(img):
    """Returns (enhanced image, name of the method that was chosen)."""
    if cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean() > BRIGHT_LIMIT:
        return img, "None"
    if noise_sigma(img) > NOISE_LIMIT:
        return denoise(img), "Denoise"
    return gamma(img), "Gamma"

# ---------- Lane detection ----------
def detect_lanes(frame):
    h, w = frame.shape[:2]
    r = 640 / max(h, w)
    nw, nh = round(w * r), round(h * r)
    top, left = (640 - nh) // 2, (640 - nw) // 2
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[top:top+nh, left:left+nw] = cv2.resize(frame, (nw, nh))
    x = (canvas[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD
    x = x.transpose(2, 0, 1)[None]
    out = get_session().run(["lane_line_seg"], {"images": x})[0][0]
    prob = out[1] / (out[0] + out[1] + 1e-6)
    return cv2.resize(prob[top:top+nh, left:left+nw], (w, h))

def find_ego_lanes(prob):
    """Pick the nearest lane line on each side of the image centre."""
    h, w = prob.shape
    mask = (prob > 0.5).astype(np.uint8)
    y_ref = int(h * 0.80)
    roi = mask.copy()
    roi[:int(h * 0.55)] = 0
    count, labels = cv2.connectedComponents(roi)
    left = right = None
    for i in range(1, count):
        ys, xs = np.nonzero(labels == i)
        if len(ys) < h * w * 0.0003 or np.ptp(ys) < h * 0.04:
            continue
        x_ref = np.polyval(np.polyfit(ys, xs, 1), y_ref)
        deg = 2 if np.ptp(ys) > h * 0.12 else 1
        fit = np.polyfit(ys, xs, deg)
        if deg == 1:
            fit = np.r_[0.0, fit]
        lane = {"x": x_ref, "fit": fit, "top": ys.min(), "bottom": ys.max(),
                "prob": float(prob[ys, xs].mean())}
        if x_ref < w / 2:
            if left is None or x_ref > left["x"]:
                left = lane
        elif right is None or x_ref < right["x"]:
            right = lane
    return left, right

# ---------- Temporal stability + confidence ----------
class LaneTracker:
    ALPHA = 0.3      # weight of the new frame
    MAX_MISS = 5     # frames to hold a lane that disappeared

    def __init__(self):
        self.lane, self.conf, self.missed = None, 0.0, 0

    def update(self, new, h, w):
        jump = abs(new["x"] - self.lane["x"]) if new and self.lane else 0
        if new is None or jump > w * 0.10:
            self.missed += 1
            self.conf *= 0.8
            if self.missed <= self.MAX_MISS:
                return self.lane
            self.lane = None
            jump = 0
            if new is None:
                self.conf = 0.0
                return None
        coverage = min((new["bottom"] - new["top"]) / (h * 0.30), 1.0)
        agreement = max(1 - jump / (w * 0.10), 0.0)
        self.conf = 0.5 * new["prob"] + 0.3 * coverage + 0.2 * agreement
        if self.lane is None:
            self.lane = new
        else:
            for key in ("x", "fit", "top", "bottom"):
                self.lane[key] = self.ALPHA * new[key] + (1 - self.ALPHA) * self.lane[key]
        self.missed = 0
        return self.lane

# ---------- Lane departure warning ----------
class DepartureWarning:
    HOLD = 5   # frames in a row before warning

    def __init__(self, threshold=20.0):
        self.threshold = threshold
        self.count, self.active, self.events = 0, False, 0

    def update(self, offset, conf):
        if offset is None or conf < 50:
            self.count, self.active = 0, False
            return "UNSURE"
        limit = self.threshold if conf >= 70 else self.threshold * 1.25
        if self.active:
            self.active = abs(offset) > limit * 0.75
        else:
            self.count = self.count + 1 if abs(offset) > limit else 0
            if self.count >= self.HOLD:
                self.active, self.count = True, 0
                self.events += 1
        if self.active:
            return "DRIFT RIGHT" if offset > 0 else "DRIFT LEFT"
        return "OK"

def lane_offset(left, right, w):
    if not (left and right):
        return None
    width = right["x"] - left["x"]
    if not w * 0.15 < width < w * 0.8:
        return None
    return (w / 2 - (left["x"] + right["x"]) / 2) / width * 100

def draw_lane(frame, lane, color):
    ys = np.arange(int(lane["top"]), int(lane["bottom"]) + 1)
    pts = np.stack([np.polyval(lane["fit"], ys), ys], axis=1).astype(np.int32)
    cv2.polylines(frame, [pts], False, color, 8)

class Pipeline:
    """One instance per video: holds the tracking and warning state."""
    def __init__(self, threshold=20.0, use_enhancement=True):
        self.left, self.right = LaneTracker(), LaneTracker()
        self.warning = DepartureWarning(threshold)
        self.use_enhancement = use_enhancement

    def process(self, frame):
        """Draws on `frame` and returns a dict of live values."""
        h, w = frame.shape[:2]
        method = "Off"
        net_input = frame
        if self.use_enhancement:
            net_input, method = adaptive_enhance(frame)
        raw_left, raw_right = find_ego_lanes(detect_lanes(net_input))
        left = self.left.update(raw_left, h, w)
        right = self.right.update(raw_right, h, w)
        offset = lane_offset(left, right, w)
        conf = min(self.left.conf, self.right.conf) * 100 if offset is not None else 0.0
        status = self.warning.update(offset, conf)
        if left:
            draw_lane(frame, left, (255, 0, 0))
        if right:
            draw_lane(frame, right, (0, 0, 255))
        if status.startswith("DRIFT"):
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 20)
        return {"offset": offset, "confidence": conf, "status": status,
                "enhancement": method, "warnings": self.warning.events}
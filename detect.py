import sys, time, os
import cv2, numpy as np, onnxruntime as ort

MODEL = "YOLOP/weights/yolop-640-640.onnx"
if not os.path.exists(MODEL):
    sys.exit("Model Not Found: git clone https://github.com/hustvl/YOLOP.git")

sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

def detect_lanes(frame):
    h, w = frame.shape[:2]
    r = 640 / max(h, w)
    nw, nh = round(w * r), round(h * r)
    top, left = (640 - nh) // 2, (640 - nw) // 2
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[top:top+nh, left:left+nw] = cv2.resize(frame, (nw, nh))
    x = (canvas[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD
    x = x.transpose(2, 0, 1)[None]
    out = sess.run(["lane_line_seg"], {"images": x})[0][0]
    mask = (out[1] > out[0]).astype(np.uint8)[top:top+nh, left:left+nw]
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

src = sys.argv[1] if len(sys.argv) > 1 else "road.mp4"
cap = cv2.VideoCapture(src)
if not cap.isOpened():
    sys.exit(f"Could not open Video: {src}")
fps = cap.get(cv2.CAP_PROP_FPS) or 25
size = (int(cap.get(3)), int(cap.get(4)))
writer = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

n, start = 0, time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame[detect_lanes(frame) == 1] = (0, 255, 0)
    writer.write(frame)
    n += 1
    if n % 25 == 0:
        print(n, "frames done")
cap.release(); writer.release()
print(f"Done: {n} frames, {n/(time.time()-start):.1f} FPS -> output.mp4")
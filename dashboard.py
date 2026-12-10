import os, tempfile, time
import cv2, numpy as np, pandas as pd, streamlit as st
from lane_core import Pipeline

st.set_page_config(page_title="Lane Monitoring Dashboard", layout="wide")
st.title("Adaptive Lane Detection and Departure Warning")

SAMPLE = "YOLOP/inference/videos/1.mp4"
with st.sidebar:
    st.header("Settings")
    upload = st.file_uploader("Road video", type=["mp4", "avi", "mov"])
    use_sample = st.checkbox("Use sample video", value=upload is None, disabled=upload is not None)
    threshold = st.slider("Warning threshold (% of lane width)", 3, 40, 20)
    enhance = st.checkbox("Adaptive lighting enhancement", value=True)
    skip = st.slider("Process every Nth frame (speed)", 1, 5, 1)
    start = st.button("Start", type="primary", use_container_width=True)
    st.caption("Offset is a percentage of lane width, not metres. "
               "A threshold of 20% is normal; lower it only for testing.")

video_col, info_col = st.columns([3, 1])
video_box = video_col.empty()
status_box = info_col.empty()
conf_box = info_col.empty()
offset_box = info_col.empty()
fps_box = info_col.empty()
enh_box = info_col.empty()
warn_box = info_col.empty()
chart_box = st.empty()
summary_box = st.empty()

STATUS_TEXT = {"OK": "🟢 LANE OK", "UNSURE": "🟡 SYSTEM UNSURE",
               "DRIFT LEFT": "🔴 DRIFTING LEFT", "DRIFT RIGHT": "🔴 DRIFTING RIGHT"}

def show(info, fps):
    status_box.metric("Warning status", STATUS_TEXT[info["status"]])
    conf_box.metric("Lane confidence", f"{info['confidence']:.0f}%")
    if info["offset"] is None:
        offset_box.metric("Lane offset", "n/a")
    else:
        side = "right" if info["offset"] > 0 else "left"
        offset_box.metric("Lane offset", f"{abs(info['offset']):.0f}% {side}")
    fps_box.metric("FPS", f"{fps:.1f}")
    enh_box.metric("Enhancement", info["enhancement"])
    warn_box.metric("Warnings so far", info["warnings"])

if start:
    if upload is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(upload.read()); tmp.close()
        path = tmp.name
    elif use_sample:
        path = SAMPLE
    else:
        st.error("Upload a video or tick 'Use sample video'."); st.stop()
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        st.error("Could not open the video."); st.stop()

    pipe = Pipeline(threshold=threshold, use_enhancement=enhance)
    rows, times, index, last = [], [], 0, {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index += 1
        if index % skip:
            continue
        t0 = time.perf_counter()
        info = pipe.process(frame)
        times.append(time.perf_counter() - t0)
        fps = len(times[-10:]) / sum(times[-10:])
        last = info
        rows.append({"frame": index, "offset %": info["offset"] if info["offset"] is not None else np.nan,
                     "confidence %": info["confidence"]})
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (960, round(960 * h / w)))
        video_box.image(small[:, :, ::-1], channels="RGB")
        show(info, fps)
        if len(rows) % 5 == 0:
            chart_box.line_chart(pd.DataFrame(rows).set_index("frame"))
    cap.release()
    if rows:
        df = pd.DataFrame(rows)
        chart_box.line_chart(df.set_index("frame"))
        jitter = df["offset %"].diff().abs().mean()
        summary_box.success(
            f"Finished: {len(rows)} frames | average FPS {len(times)/sum(times):.1f} | "
            f"average confidence {df['confidence %'].mean():.0f}% | "
            f"offset jitter {jitter:.2f} per frame | warnings {last['warnings']}")
else:
    st.info("Choose a video in the sidebar and press **Start**.")
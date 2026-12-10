# AI-Based Adaptive Lane Detection and Lane Departure Warning System

A lane detection pipeline that adds adaptive lighting enhancement, temporal
stabilisation, a confidence score and a confidence-aware departure warning on top
of a pretrained lane segmentation model, with a live monitoring dashboard.

![Dashboard](docs/dashboard.png)

## Features

| Feature | Status |
|---|---|
| Lane detection (pretrained YOLOP, ONNX) | Done |
| Left/right ego-lane selection and curve fitting | Done (curves not yet tested on a curved road) |
| Lane offset from centre (% of lane width) | Done |
| Temporal lane stability (frame-to-frame smoothing) | Done |
| Lane confidence score | Done (heuristic, not calibrated) |
| Confidence-aware departure warning | Done |
| Adaptive lighting enhancement (gamma / denoise chosen per frame) | Done (tested on simulated night only) |
| Monitoring dashboard (Streamlit) | Done |
| Evaluation module (lane-level F1, FPS, inference time) | Code tested; not yet run on real CULane data |
| Faded lane marking detection | Not built |

## How it works

```
Video frame
   -> Adaptive enhancement (brightness + noise check: none / gamma / denoise)
   -> YOLOP lane segmentation
   -> Pick nearest left and right lane, fit curve
   -> Temporal smoothing + confidence score
   -> Lane offset from centre
   -> Departure warning (threshold depends on confidence)
   -> Dashboard
```

- **Confidence** = 0.5 x model probability + 0.3 x visible lane length + 0.2 x agreement
  with the previous frame. It is a designed score, not a calibrated probability.
- **Warning** needs the offset to stay above the threshold for 5 frames. When
  confidence is between 50% and 70%, the threshold is raised by 25%. Below 50%
  the system reports "unsure" instead of warning.
- **Adaptive enhancement:** bright frames are left alone; dark frames with low noise
  get gamma correction; dark noisy frames get denoising.

## Results

### Temporal stability (one 267-frame sample video)

| | Raw | Smoothed |
|---|---|---|
| Average offset change per frame (jitter) | 0.48 | 0.09 |
| Frames with an offset available | 256 / 267 | 267 / 267 |

### Adaptive enhancement (SIMULATED night, lane F1)

Night frames were **simulated** by darkening and adding noise to a daytime video.
F1 is measured against the model's own detections on the original daytime frames,
**not** against human-labelled ground truth.

| Condition | None | Gamma | CLAHE | Denoise | Adaptive |
|---|---|---|---|---|---|
| Daylight | 1.00 | 0.92 | 0.85 | 0.93 | 1.00 |
| Evening, clean | 0.85 | 0.89 | 0.85 | 0.82 | 0.89 |
| Evening, noisy | 0.68 | 0.59 | 0.30 | 0.77 | 0.77 |
| Night, clean | 0.70 | 0.83 | 0.80 | 0.66 | 0.83 |
| Night, noisy | 0.16 | 0.03 | 0.00 | 0.25 | 0.25 |

No single fixed method wins everywhere; choosing per frame matches the best
fixed method in each condition. The brightness and noise thresholds (80 and 1.5)
were chosen on this same video, so they are not validated.

### Speed

About 2 to 3 FPS on a laptop CPU with the 640x640 ONNX model. Denoising alone
costs roughly 0.5 to 2 seconds per frame, so it is not suitable for real-time use
without a GPU or a faster method.

## Limitations

- Night results are simulated; real labelled night data has not been evaluated yet.
- The pretrained model was trained on BDD100K, not CULane, so CULane scores will
  measure transfer to new data.
- Offset is a percentage of lane width, not metres, and assumes the camera is
  mounted at the centre of the vehicle.
- No turn-indicator input, so intentional lane changes also trigger warnings.
- Very dark and noisy night frames are still mostly undetected.
- Tested on one short sample video; not a safety-certified system.

## Installation

```bash
git clone https://github.com/hustvl/YOLOP.git
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

## Usage

Run the dashboard (uses the sample video from the YOLOP repo by default):

```bash
streamlit run dashboard.py
```

Command-line scripts, one per development stage:

```bash
python detect.py road.mp4                  # Stage 1: raw lane detection
python stage2.py road.mp4                  # Stage 2: left/right lanes + offset
python stage3.py road.mp4                  # Stage 3: smoothing + confidence
python stage4.py road.mp4 [threshold]      # Stage 4: departure warning
```

Evaluate on labelled data (CULane format, one `.lines.txt` label file per image):

```bash
python culane_subset.py ARCHIVE_DIR data 60     # extract a small CULane subset
python evaluate.py data data/night.txt "Night"
```

## Project structure

```
lane_core.py        Pipeline: enhancement, detection, tracking, warning
dashboard.py        Streamlit monitoring dashboard
detect.py           Stage 1 script
stage2.py ... stage4.py   Incremental stage scripts
evaluate.py         Condition-wise evaluation (lane F1, FPS, timing)
culane_subset.py    Extract a labelled CULane subset
```

## Acknowledgements

- Lane segmentation model: [YOLOP](https://github.com/hustvl/YOLOP) (MIT licence).
- Evaluation format: [CULane](https://xingangpan.github.io/projects/CULane.html).

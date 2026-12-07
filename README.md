# Cam Feed AI Classifier

Classify what your camera sees, live, with a pretrained image model.
It comes in two versions:

| Version | Location | Runs on | Model |
|---|---|---|---|
| **Web** | [`docs/`](docs/) | Any modern browser (desktop or phone), hosted on GitHub Pages | MobileNet v2 (TensorFlow.js) |
| **Python** | [`python/`](python/) | Desktop: webcam, video file or IP camera (RTSP/HTTP) | MobileNetV3 (PyTorch) |

Both models recognise the 1000 ImageNet classes (animals, objects, vehicles, food and more).

## Web version

All processing happens on your device, and no video is uploaded.

**Run locally**

```bash
cd docs
python3 -m http.server 8000
# open http://localhost:8000 and press "Start camera"
```

The camera only works on `https://` or `localhost`.

**Deploy to GitHub Pages**

1. Merge to `main`.
2. In the repo, go to **Settings → Pages → Source** and choose **GitHub Actions**.
3. The `Deploy web classifier to GitHub Pages` workflow publishes `docs/` to
   `https://<user>.github.io/<repo>/`.

**Features:** top‑5 predictions with confidence bars, an on‑video label, a camera picker
(front/back/USB), a confidence threshold, pause, PNG snapshots, a log of class changes and an FPS counter.

## Python version

```bash
cd python
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python cam_classifier.py                         # default webcam
python cam_classifier.py --source 1              # another webcam
python cam_classifier.py --source rtsp://user:pass@cam-ip/stream
python cam_classifier.py --model large --log detections.csv
python cam_classifier.py --headless --every 5     # no window, classify every 5th frame
```

Keys: `q`/`Esc` quits, `p` pauses and `s` saves a snapshot.

| Option | Default | Description |
|---|---|---|
| `--source` | `0` | Camera index, video file path or stream URL |
| `--model` | `small` | `small` (faster) or `large` (more accurate) MobileNetV3 |
| `--topk` | `3` | Number of predictions to show |
| `--threshold` | `0.10` | Minimum probability to display |
| `--every` | `1` | Classify every Nth frame |
| `--log` | – | CSV file that receives a row each time the top class changes |
| `--headless` | off | Print predictions only, with no window |

The Python version uses a CUDA GPU automatically if one is available.

## Factory monitor

[`factory/`](factory/) connects to CCTV cameras (RTSP) and gives a password-protected dashboard with station activity, exit alerts with video clips, and restricted-area alerts. It does not use face recognition. See [`factory/README.md`](factory/README.md).

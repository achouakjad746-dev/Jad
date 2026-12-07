#!/usr/bin/env python3
"""Cam Feed AI Classifier — desktop version.

Reads frames from a webcam, video file, or stream URL (RTSP/HTTP), classifies
each frame with a pretrained ImageNet MobileNetV3 model, and overlays the top
predictions on the live video.

Usage:
    python cam_classifier.py                      # default webcam (index 0)
    python cam_classifier.py --source 1           # second webcam
    python cam_classifier.py --source rtsp://...  # IP camera stream
    python cam_classifier.py --source clip.mp4 --log detections.csv

Keys: q / Esc = quit, p = pause, s = save snapshot.
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime

import cv2
import torch
from PIL import Image
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Classify a live camera feed.")
    p.add_argument("--source", default="0", help="Camera index, video file, or stream URL")
    p.add_argument("--model", choices=["small", "large"], default="small")
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--threshold", type=float, default=0.10, help="Min probability to display")
    p.add_argument("--every", type=int, default=1, help="Classify every Nth frame")
    p.add_argument("--log", help="Append top-1 class changes to this CSV file")
    p.add_argument("--headless", action="store_true", help="No window; print predictions only")
    return p.parse_args()


def load_model(size: str):
    if size == "large":
        weights = MobileNet_V3_Large_Weights.DEFAULT
        model = mobilenet_v3_large(weights=weights)
    else:
        weights = MobileNet_V3_Small_Weights.DEFAULT
        model = mobilenet_v3_small(weights=weights)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)
    return model, weights.transforms(), weights.meta["categories"], device


@torch.inference_mode()
def classify(frame_bgr, model, preprocess, categories, device, topk):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    x = preprocess(Image.fromarray(rgb)).unsqueeze(0).to(device)
    probs = model(x).softmax(dim=1)[0]
    values, indices = probs.topk(topk)
    return [(categories[i], float(v)) for v, i in zip(values.tolist(), indices.tolist())]


def draw(frame, preds, fps):
    y = 30
    for label, prob in preds:
        text = f"{label}: {prob * 100:.1f}%"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (8, y - h - 8), (16 + w, y + 6), (0, 0, 0), -1)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (142, 207, 62), 2)
        y += h + 18
    cv2.putText(frame, f"{fps:.1f} fps", (frame.shape[1] - 110, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def main() -> None:
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    model, preprocess, categories, device = load_model(args.model)
    print(f"Model: MobileNetV3-{args.model} on {device}. Press q to quit.")

    log_file = open(args.log, "a", newline="") if args.log else None
    writer = csv.writer(log_file) if log_file else None

    preds: list[tuple[str, float]] = []
    last_top = None
    paused = False
    frame_idx = 0
    fps = 0.0
    t_prev = time.perf_counter()

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    print("End of stream.")
                    break
                if frame_idx % args.every == 0:
                    raw = classify(frame, model, preprocess, categories, device, args.topk)
                    preds = [p for p in raw if p[1] >= args.threshold]
                    top = preds[0][0] if preds else None
                    if top and top != last_top:
                        stamp = datetime.now().isoformat(timespec="seconds")
                        print(f"[{stamp}] {top} ({preds[0][1] * 100:.1f}%)")
                        if writer:
                            writer.writerow([stamp, top, f"{preds[0][1]:.4f}"])
                            log_file.flush()
                    last_top = top
                frame_idx += 1

                now = time.perf_counter()
                inst = 1.0 / max(now - t_prev, 1e-6)
                fps = inst if fps == 0 else fps * 0.9 + inst * 0.1
                t_prev = now

            if args.headless:
                continue

            display = frame.copy()
            draw(display, preds, fps)
            cv2.imshow("Cam Feed AI Classifier", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("p"):
                paused = not paused
            if key == ord("s"):
                name = f"snapshot-{int(time.time())}.png"
                cv2.imwrite(name, display)
                print(f"Saved {name}")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if log_file:
            log_file.close()


if __name__ == "__main__":
    main()

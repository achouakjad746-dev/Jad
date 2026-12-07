"""One worker thread per camera: read frames, detect people, apply zone rules."""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .clips import ClipRecorder
from .config import Camera, Config, Zone
from .store import Store

log = logging.getLogger(__name__)

# Prefer TCP for RTSP: fewer broken frames on busy factory networks.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

DISPLAY_WIDTH = 960
EXIT_REPEAT_SECONDS = 60      # ignore the same person in the same exit zone for this long
RESTRICTED_COOLDOWN = 30      # at most one restricted-zone alert per zone in this window
MOTION_PIXEL_THRESHOLD = 25
MOTION_ACTIVE_FRACTION = 0.004

_MODEL_LOAD_LOCK = threading.Lock()  # one camera downloads/loads the model at a time

COLOURS = {  # BGR
    "station": (90, 200, 90),
    "station_empty": (150, 150, 150),
    "exit": (0, 160, 255),
    "restricted": (60, 60, 230),
    "person": (255, 170, 40),
    "item": (0, 230, 255),
}


class FrameSource(threading.Thread):
    """Reads a camera continuously and keeps only the newest frame."""

    def __init__(self, source, loop: bool, name: str):
        super().__init__(daemon=True, name=f"src-{name}")
        self.source = source
        self.loop = loop
        self.is_file = isinstance(source, str) and Path(source).exists()
        self.online = False
        self.finished = False
        self._frame = None
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def get(self):
        with self._lock:
            return self._frame, self._seq

    def stop(self):
        self._stop.set()

    def run(self):
        while not self._stop.is_set():
            api = cv2.CAP_FFMPEG if isinstance(self.source, str) else cv2.CAP_ANY
            cap = cv2.VideoCapture(self.source, api)
            if not cap.isOpened():
                log.warning("Cannot open camera %s; retrying in 5 s", self.name)
                self.online = False
                self._stop.wait(5)
                continue
            delay = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 25) if self.is_file else 0.0
            while not self._stop.is_set():
                t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    break
                with self._lock:
                    self._frame = frame
                    self._seq += 1
                self.online = True
                if delay:  # play files at their real speed
                    time.sleep(max(0.0, delay - (time.monotonic() - t0)))
            cap.release()
            self.online = False
            if self.is_file and not self.loop:
                self.finished = True
                return
            if not self.is_file:
                log.warning("Lost camera %s; reconnecting", self.name)
                self._stop.wait(2)


class Detector:
    """YOLO person + carried-item detector with ByteTrack tracking."""

    def __init__(self, cfg: Config):
        from ultralytics import YOLO  # imported here so the web UI loads fast

        with _MODEL_LOAD_LOCK:
            self.model = YOLO(cfg.model)
        lookup = {name: i for i, name in self.model.names.items()}
        if "person" not in lookup:
            raise ValueError(f"Model {cfg.model} has no 'person' class")
        self.person = lookup["person"]
        self.items = {lookup[c]: c for c in cfg.carry_classes if c in lookup}
        missing = [c for c in cfg.carry_classes if c not in lookup]
        if missing:
            log.warning("Model %s cannot detect %s; ignoring them", cfg.model, missing)
        self.classes = [self.person, *self.items]
        self.conf = cfg.confidence
        self.device = cfg.device

    def __call__(self, frame):
        r = self.model.track(frame, persist=True, classes=self.classes, conf=self.conf,
                             device=self.device, verbose=False, tracker="bytetrack.yaml")[0]
        persons, items = [], []
        if r.boxes is None or len(r.boxes) == 0:
            return persons, items
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [None] * len(cls)
        for box, c, tid in zip(xyxy, cls, ids):
            if c == self.person and tid is not None:
                persons.append((int(tid), box))
            elif c in self.items:
                items.append((self.items[c], box))
        return persons, items


class ZoneGeometry:
    def __init__(self, zone: Zone, w: int, h: int, small_w: int, small_h: int):
        self.pts = np.array([[x * w, y * h] for x, y in zone.polygon], np.int32)
        small = np.array([[x * small_w, y * small_h] for x, y in zone.polygon], np.int32)
        self.small_mask = np.zeros((small_h, small_w), np.uint8)
        cv2.fillPoly(self.small_mask, [small], 255)
        self.small_area = max(1, int(np.count_nonzero(self.small_mask)))

    def contains(self, x: float, y: float) -> bool:
        return cv2.pointPolygonTest(self.pts, (float(x), float(y)), False) >= 0


@dataclass
class ZoneState:
    present: set[int] = field(default_factory=set)
    staffed: bool = False
    active: bool = False
    last_staffed: float = field(default_factory=time.time)
    empty_alerted: bool = False
    seen: dict[int, float] = field(default_factory=dict)
    last_alert: float = 0.0


def carried_items(person_box, items) -> list[str]:
    """Items whose centre lies inside the person's box (widened by 25%)."""
    x1, y1, x2, y2 = person_box
    pad = 0.25 * (x2 - x1)
    found = []
    for name, (a1, b1, a2, b2) in items:
        cx, cy = (a1 + a2) / 2, (b1 + b2) / 2
        if x1 - pad <= cx <= x2 + pad and y1 <= cy <= y2:
            found.append(name)
    return sorted(set(found))


class CameraWorker(threading.Thread):
    def __init__(self, cam: Camera, cfg: Config, store: Store):
        super().__init__(daemon=True, name=f"cam-{cam.id}")
        self.cam, self.cfg, self.store = cam, cfg, store
        self.media_dir = cfg.storage_dir / "media"
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.source = FrameSource(cam.source, cam.loop, cam.id)
        self.recorder = ClipRecorder(self.media_dir, cam.process_fps, cfg.clip_pre_seconds,
                                     cfg.clip_post_seconds, store.set_clip)
        self.state = {z.id: ZoneState() for z in cam.zones}
        self._geom_size = None
        self._geoms: dict[str, ZoneGeometry] = {}
        self._prev_gray = None
        self._last_ts = None
        self._pending: dict[tuple[int, str], list[float]] = {}
        self._last_flush = time.time()
        self._stop = threading.Event()
        self.ready = False
        self.error: str | None = None
        self.people_now = 0
        self.fps = 0.0
        self.last_frame_ts = 0.0
        self.jpeg: bytes | None = None       # annotated
        self.raw_jpeg: bytes | None = None   # clean, for the zone editor

    # ---------------------------------------------------------------- loop
    def stop(self):
        self._stop.set()

    def run(self):
        try:
            detector = Detector(self.cfg)
        except Exception as exc:  # noqa: BLE001
            self.error = f"Model failed to load: {exc}"
            log.exception("Camera %s: model failed to load", self.cam.id)
            return
        self.ready = True
        self.source.start()
        interval = 1.0 / self.cam.process_fps
        last_seq = -1
        last_start = None
        while not self._stop.is_set():
            t0 = time.monotonic()
            frame, seq = self.source.get()
            if frame is None or seq == last_seq:
                self._stop.wait(0.05)
                continue
            last_seq = seq
            if last_start is not None:
                inst = 1.0 / max(t0 - last_start, 1e-3)
                self.fps = inst if not self.fps else 0.9 * self.fps + 0.1 * inst
            last_start = t0
            try:
                self.process(frame, detector, time.time())
            except Exception:  # noqa: BLE001
                log.exception("Camera %s: error while processing a frame", self.cam.id)
            self._stop.wait(max(0.0, interval - (time.monotonic() - t0)))
        self.source.stop()
        self.flush()
        self.recorder.close()

    @property
    def online(self) -> bool:
        return self.source.online and time.time() - self.last_frame_ts < 10

    # ------------------------------------------------------------- per frame
    def process(self, frame, detector, now: float) -> None:
        h, w = frame.shape[:2]
        scale = DISPLAY_WIDTH / w
        display = cv2.resize(frame, (DISPLAY_WIDTH, int(h * scale))) if w != DISPLAY_WIDTH else frame.copy()
        dh, dw = display.shape[:2]
        sw, sh = 320, max(1, int(320 * dh / dw))
        if self._geom_size != (dw, dh):
            self._geoms = {z.id: ZoneGeometry(z, dw, dh, sw, sh) for z in self.cam.zones}
            self._geom_size = (dw, dh)
            self._prev_gray = None

        local = self.cfg.local(now)
        in_shift = self.cfg.in_shift(local)
        dt = 0.0 if self._last_ts is None else min(now - self._last_ts, 5.0)
        self._last_ts = now

        persons, items = detector(frame)
        persons = [(tid, box * scale) for tid, box in persons]
        items = [(name, box * scale) for name, box in items]
        self.people_now = len(persons)

        gray = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(display, (sw, sh)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        motion = None
        if self._prev_gray is not None:
            motion = cv2.absdiff(gray, self._prev_gray) > MOTION_PIXEL_THRESHOLD
        self._prev_gray = gray

        feet = {tid: ((b[0] + b[2]) / 2, b[3]) for tid, b in persons}
        boxes = dict(persons)
        self._raw = display.copy()
        events = []
        for zone in self.cam.zones:
            st, geom = self.state[zone.id], self._geoms[zone.id]
            present = {tid for tid, (fx, fy) in feet.items() if geom.contains(fx, fy)}
            if zone.type == "station":
                moving = 0.0
                if motion is not None:
                    moving = float(np.count_nonzero(motion & (geom.small_mask > 0)) / geom.small_area)
                self._station(zone, st, present, moving, now, dt, in_shift, events)
            elif zone.type == "exit":
                self._exit(zone, st, present, boxes, items, now, in_shift, events)
            elif zone.type == "restricted":
                self._restricted(zone, st, present, now, in_shift, events)
            st.present = present

        self._draw(display, persons, items, local, in_shift)
        self.recorder.add_frame(display)
        ok, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            self.jpeg = buf.tobytes()
        ok, buf = cv2.imencode(".jpg", self._raw, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            self.raw_jpeg = buf.tobytes()
        self.last_frame_ts = now

        for zone, kind, severity, message, clip in events:
            self._record(now, zone, kind, severity, message, clip)
        if now - self._last_flush > 30:
            self.flush()

    # ------------------------------------------------------------ zone rules
    def _station(self, zone, st, present, moving, now, dt, in_shift, events):
        st.staffed = bool(present)
        st.active = bool(st.staffed and moving >= MOTION_ACTIVE_FRACTION)
        if in_shift and dt > 0:
            acc = self._pending.setdefault((int(now // 60), zone.id), [0.0, 0.0, 0.0])
            acc[0] += dt
            acc[1] += dt if st.staffed else 0.0
            acc[2] += dt if st.active else 0.0
        if st.staffed or not in_shift:
            st.last_staffed = now
            st.empty_alerted = False
        elif not st.empty_alerted and now - st.last_staffed >= zone.idle_alert_minutes * 60:
            st.empty_alerted = True
            mins = int((now - st.last_staffed) // 60)
            events.append((zone, "station_empty", "warning",
                           f"{zone.name} has been empty for {mins} min", False))

    def _exit(self, zone, st, present, boxes, items, now, in_shift, events):
        st.seen = {t: s for t, s in st.seen.items() if now - s < EXIT_REPEAT_SECONDS}
        for tid in sorted(present - st.present):
            if tid in st.seen:
                continue
            st.seen[tid] = now
            carrying = carried_items(boxes[tid], items)
            reasons = []
            if carrying:
                reasons.append("carrying " + ", ".join(carrying))
            if not in_shift:
                reasons.append("outside working hours")
            severity = "alert" if reasons else "info"
            msg = f"Person #{tid} at {zone.name}" + (f": {'; '.join(reasons)}" if reasons else "")
            events.append((zone, "exit", severity, msg, bool(reasons) or zone.clip_all))

    def _restricted(self, zone, st, present, now, in_shift, events):
        new = present - st.present
        if not new or not (zone.always_alert or not in_shift):
            return
        if now - st.last_alert < RESTRICTED_COOLDOWN:
            return
        st.last_alert = now
        who = ", ".join(f"#{t}" for t in sorted(new))
        when = "" if zone.always_alert and in_shift else " outside working hours"
        events.append((zone, "restricted", "alert", f"Person {who} entered {zone.name}{when}", True))

    def _record(self, now, zone, kind, severity, message, clip):
        thumb = None
        if self.jpeg:
            thumb = f"{self.cam.id}-{int(now * 1000)}.jpg"
            (self.media_dir / thumb).write_bytes(self.jpeg)
        event_id = self.store.add_event(now, self.cam.id, zone.id, kind, severity, message, thumb)
        log.info("[%s] %s: %s", self.cam.name, severity.upper(), message)
        if clip:
            self.recorder.trigger(event_id, f"{self.cam.id}-{event_id}.mp4")

    def flush(self):
        pending, self._pending = self._pending, {}
        self._last_flush = time.time()
        if pending:
            self.store.add_station_time(
                (minute, self.cam.id, zid, *vals) for (minute, zid), vals in pending.items())

    # ---------------------------------------------------------------- drawing
    def _draw(self, img, persons, items, local, in_shift):
        overlay = img.copy()
        for zone in self.cam.zones:
            st, geom = self.state[zone.id], self._geoms[zone.id]
            key = zone.type if zone.type != "station" or st.staffed else "station_empty"
            cv2.fillPoly(overlay, [geom.pts], COLOURS[key])
        cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)
        for zone in self.cam.zones:
            st, geom = self.state[zone.id], self._geoms[zone.id]
            key = zone.type if zone.type != "station" or st.staffed else "station_empty"
            cv2.polylines(img, [geom.pts], True, COLOURS[key], 2)
            label = zone.name
            if zone.type == "station":
                label += " - active" if st.active else (" - staffed" if st.staffed else " - empty")
            x, y = geom.pts.min(axis=0)
            _label(img, label, int(x) + 4, int(y) + 20, COLOURS[key])
        for tid, (x1, y1, x2, y2) in persons:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), COLOURS["person"], 2)
            _label(img, f"#{tid}", int(x1), max(16, int(y1) - 4), COLOURS["person"])
        for name, (x1, y1, x2, y2) in items:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), COLOURS["item"], 2)
            _label(img, name, int(x1), int(y2) + 16, COLOURS["item"])
        status = f"{self.cam.name}  {local:%H:%M:%S}  people: {len(persons)}"
        status += "" if in_shift else "  (outside shift)"
        _label(img, status, 8, img.shape[0] - 10, (255, 255, 255))


def _label(img, text, x, y, colour):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)

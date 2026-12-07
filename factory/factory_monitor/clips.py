"""Record short video clips around events (H.264 MP4, plays on iPhone/iPad)."""
from __future__ import annotations

import logging
import queue
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import imageio_ffmpeg
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class _Job:
    event_id: int
    path: Path
    remaining: int
    frames: list[np.ndarray] = field(default_factory=list)


class ClipRecorder:
    """Keeps a few seconds of recent frames; on trigger, saves before + after."""

    def __init__(self, media_dir: Path, fps: float, pre_s: float, post_s: float, on_saved):
        self.media_dir = media_dir
        self.fps = max(1.0, fps)
        self.post = max(1, int(post_s * self.fps))
        self.buffer: deque[np.ndarray] = deque(maxlen=max(1, int(pre_s * self.fps)))
        self.jobs: list[_Job] = []
        self.on_saved = on_saved
        self._queue: queue.Queue[_Job | None] = queue.Queue()
        self._thread = threading.Thread(target=self._writer, daemon=True)
        self._thread.start()

    def add_frame(self, frame: np.ndarray) -> None:
        self.buffer.append(frame)
        for job in self.jobs:
            job.frames.append(frame)
            job.remaining -= 1
        for job in [j for j in self.jobs if j.remaining <= 0]:
            self.jobs.remove(job)
            self._queue.put(job)

    def trigger(self, event_id: int, name: str) -> None:
        self.jobs.append(_Job(event_id, self.media_dir / name, self.post, list(self.buffer)))

    def close(self) -> None:
        for job in self.jobs:
            self._queue.put(job)
        self.jobs = []
        self._queue.put(None)
        self._thread.join(timeout=30)

    def _writer(self) -> None:
        while (job := self._queue.get()) is not None:
            try:
                self._write(job)
                self.on_saved(job.event_id, job.path.name)
            except Exception:  # noqa: BLE001
                log.exception("Could not save clip %s", job.path)

    def _write(self, job: _Job) -> None:
        if not job.frames:
            return
        h, w = job.frames[0].shape[:2]
        tmp = job.path.with_suffix(".part.mp4")
        writer = imageio_ffmpeg.write_frames(
            str(tmp), (w, h), fps=self.fps, codec="libx264", pix_fmt_in="bgr24",
            macro_block_size=2, quality=6, output_params=["-movflags", "+faststart"],
            ffmpeg_log_level="error",
        )
        writer.send(None)
        for f in job.frames:
            if f.shape[:2] == (h, w):
                writer.send(np.ascontiguousarray(f))
        writer.close()
        tmp.replace(job.path)

"""Load and validate the YAML configuration."""
from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

log = logging.getLogger(__name__)

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
ZONE_TYPES = {"station", "exit", "restricted"}


@dataclass
class Shift:
    days: set[int]
    start: dt.time
    end: dt.time

    def contains(self, t: dt.datetime) -> bool:
        now = t.time()
        if self.start == self.end:  # whole day
            return t.weekday() in self.days
        if self.start < self.end:
            return t.weekday() in self.days and self.start <= now < self.end
        # Overnight shift: begins on a listed day and ends the next morning.
        if now >= self.start:
            return t.weekday() in self.days
        if now < self.end:
            return (t.weekday() - 1) % 7 in self.days
        return False


@dataclass
class Zone:
    id: str
    name: str
    type: str
    polygon: list[tuple[float, float]]
    idle_alert_minutes: float = 15.0
    always_alert: bool = False
    clip_all: bool = False


@dataclass
class Camera:
    id: str
    name: str
    source: str | int
    process_fps: float = 5.0
    loop: bool = False
    zones: list[Zone] = field(default_factory=list)


@dataclass
class Config:
    site_name: str
    timezone: ZoneInfo
    storage_dir: Path
    retention_days: int
    model: str
    device: str | None
    confidence: float
    carry_classes: list[str]
    clip_pre_seconds: float
    clip_post_seconds: float
    web_host: str
    web_port: int
    username: str
    password: str
    shifts: list[Shift]
    cameras: list[Camera]

    def local(self, ts: float) -> dt.datetime:
        return dt.datetime.fromtimestamp(ts, self.timezone)

    def in_shift(self, t: dt.datetime) -> bool:
        if not self.shifts:
            return True
        return any(s.contains(t) for s in self.shifts)

    def day_start(self, ts: float) -> float:
        d = self.local(ts)
        return d.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def _time(value, where: str) -> dt.time:
    try:
        h, m = str(value).split(":")
        return dt.time(int(h) % 24, int(m))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"{where}: time must look like 08:00, got {value!r}") from exc


def _zone(raw: dict, where: str) -> Zone:
    for key in ("id", "type", "polygon"):
        if key not in raw:
            raise ValueError(f"{where}: missing '{key}'")
    ztype = raw["type"]
    if ztype not in ZONE_TYPES:
        raise ValueError(f"{where}: type must be one of {sorted(ZONE_TYPES)}, got {ztype!r}")
    poly = [(float(x), float(y)) for x, y in raw["polygon"]]
    if len(poly) < 3:
        raise ValueError(f"{where}: polygon needs at least 3 points")
    if any(not (0 <= v <= 1) for p in poly for v in p):
        raise ValueError(f"{where}: polygon points are fractions of the image, between 0 and 1")
    return Zone(
        id=str(raw["id"]),
        name=str(raw.get("name", raw["id"])),
        type=ztype,
        polygon=poly,
        idle_alert_minutes=float(raw.get("idle_alert_minutes", 15)),
        always_alert=bool(raw.get("always_alert", False)),
        clip_all=bool(raw.get("clip_all", False)),
    )


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    base = path.parent
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    shifts = []
    for i, s in enumerate(raw.get("shifts", [])):
        where = f"shifts[{i}]"
        days = s.get("days", DAYS)
        try:
            day_ids = {DAYS.index(str(d).lower()[:3]) for d in days}
        except ValueError as exc:
            raise ValueError(f"{where}: days must be mon..sun") from exc
        shifts.append(Shift(day_ids, _time(s["start"], where), _time(s["end"], where)))

    cameras = []
    seen = set()
    for i, c in enumerate(raw.get("cameras", [])):
        where = f"cameras[{i}]"
        if "id" not in c or "source" not in c:
            raise ValueError(f"{where}: needs 'id' and 'source'")
        cid = str(c["id"])
        if cid in seen:
            raise ValueError(f"{where}: duplicate camera id {cid!r}")
        seen.add(cid)
        source = c["source"]
        if isinstance(source, int) or str(source).isdigit():
            source = int(source)
        elif "://" not in str(source):
            source = str((base / str(source)).resolve())  # local video file
        zones = [_zone(z, f"{where}.zones[{j}]") for j, z in enumerate(c.get("zones", []))]
        if len({z.id for z in zones}) != len(zones):
            raise ValueError(f"{where}: zone ids must be unique")
        cameras.append(Camera(
            id=cid,
            name=str(c.get("name", cid)),
            source=source,
            process_fps=float(c.get("process_fps", 5)),
            loop=bool(c.get("loop", False)),
            zones=zones,
        ))
    if not cameras:
        raise ValueError("config: add at least one camera under 'cameras'")

    web = raw.get("web", {})
    password = str(web.get("password", ""))
    if not password:
        raise ValueError("web.password must be set: the dashboard shows camera footage")
    if password in {"change-me", "admin", "password"}:
        log.warning("The dashboard password is still the default. Change web.password.")

    clips = raw.get("clips", {})
    device = str(raw.get("device", "auto"))
    return Config(
        site_name=str(raw.get("site_name", "Factory")),
        timezone=ZoneInfo(str(raw.get("timezone", "Africa/Casablanca"))),
        storage_dir=(base / str(raw.get("storage_dir", "data"))).resolve(),
        retention_days=int(raw.get("retention_days", 30)),
        model=str(raw.get("model", "yolo11n.pt")),
        device=None if device == "auto" else device,
        confidence=float(raw.get("confidence", 0.4)),
        carry_classes=list(raw.get("carry_classes", ["backpack", "handbag", "suitcase"])),
        clip_pre_seconds=float(clips.get("seconds_before", 5)),
        clip_post_seconds=float(clips.get("seconds_after", 5)),
        web_host=str(web.get("host", "0.0.0.0")),
        web_port=int(web.get("port", 8080)),
        username=str(web.get("username", "admin")),
        password=password,
        shifts=shifts,
        cameras=cameras,
    )

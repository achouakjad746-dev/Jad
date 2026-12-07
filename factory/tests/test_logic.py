import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from factory_monitor.camera import ZoneState, carried_items  # noqa: E402
from factory_monitor.config import Shift, Zone, load_config  # noqa: E402
from factory_monitor.store import Store  # noqa: E402

TZ = dt.timezone.utc


def at(day, hh, mm=0):  # 2026-12-07 is a Monday
    return dt.datetime(2026, 12, 7 + day, hh, mm, tzinfo=TZ)


def test_day_shift():
    s = Shift({0, 1, 2, 3, 4, 5}, dt.time(8), dt.time(17))
    assert s.contains(at(0, 8))
    assert not s.contains(at(0, 17))
    assert not s.contains(at(6, 10))  # Sunday


def test_night_shift_wraps_midnight():
    s = Shift({0}, dt.time(22), dt.time(6))
    assert s.contains(at(0, 23))
    assert s.contains(at(1, 5))       # Tuesday morning belongs to Monday's shift
    assert not s.contains(at(1, 23))


def test_whole_day_shift():
    s = Shift({0}, dt.time(0), dt.time(0))
    assert s.contains(at(0, 0)) and s.contains(at(0, 23, 59))


def test_carried_items():
    person = np.array([100, 100, 200, 400])
    assert carried_items(person, [("backpack", np.array([150, 200, 210, 260]))]) == ["backpack"]
    assert carried_items(person, [("handbag", np.array([500, 200, 560, 260]))]) == []


def test_config_example_loads():
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.example.yaml")
    assert cfg.cameras and cfg.cameras[1].zones[0].type == "exit"


def test_store_roundtrip(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    now = time.time()
    eid = store.add_event(now, "cam", "door", "exit", "alert", "test")
    store.add_station_time([(int(now // 60), "cam", "st", 60, 30, 15)])
    store.add_station_time([(int(now // 60), "cam", "st", 60, 30, 15)])
    assert store.event_counts(now - 10)["to_review"] == 1
    store.mark_reviewed(eid)
    assert store.event_counts(now - 10)["to_review"] == 0
    assert store.station_totals(now - 120)[("cam", "st")] == (120, 60, 30)


def test_station_empty_warning():
    from factory_monitor.camera import CameraWorker

    zone = Zone("st", "Station 1", "station", [(0, 0), (1, 0), (1, 1)], idle_alert_minutes=1)
    worker = CameraWorker.__new__(CameraWorker)
    worker._pending = {}
    st = ZoneState(last_staffed=0)
    events = []
    worker._station(zone, st, set(), 0.0, 61, 1.0, True, events)
    assert events and events[0][1] == "station_empty"
    events.clear()
    worker._station(zone, st, set(), 0.0, 62, 1.0, True, events)
    assert not events  # warns only once until someone returns

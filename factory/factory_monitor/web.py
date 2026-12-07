"""Dashboard web server (password protected)."""
from __future__ import annotations

import hmac
import time
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_from_directory

from .camera import CameraWorker
from .config import Config
from .store import Store

STATIC = Path(__file__).parent / "static"


def create_app(cfg: Config, store: Store, workers: list[CameraWorker]) -> Flask:
    app = Flask(__name__, static_folder=None)
    by_id = {w.cam.id: w for w in workers}
    media_dir = cfg.storage_dir / "media"

    @app.before_request
    def require_login():
        auth = request.authorization
        ok = (auth is not None
              and hmac.compare_digest(auth.username or "", cfg.username)
              and hmac.compare_digest(auth.password or "", cfg.password))
        if not ok:
            return Response("Login required", 401,
                            {"WWW-Authenticate": 'Basic realm="Factory monitor"'})
        return None

    @app.after_request
    def no_cache(resp):
        resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    @app.get("/")
    def dashboard():
        return send_from_directory(STATIC, "dashboard.html")

    @app.get("/zones/<cam_id>")
    def zone_editor(cam_id):
        if cam_id not in by_id:
            abort(404)
        return send_from_directory(STATIC, "zones.html")

    @app.get("/api/status")
    def status():
        now = time.time()
        today = cfg.day_start(now)
        totals = store.station_totals(today)
        stations, cameras = [], []
        for w in workers:
            cameras.append({
                "id": w.cam.id, "name": w.cam.name, "online": w.online, "ready": w.ready,
                "error": w.error, "people": w.people_now, "fps": round(w.fps, 1),
            })
            for z in w.cam.zones:
                if z.type != "station":
                    continue
                st = w.state[z.id]
                sampled, staffed, active = totals.get((w.cam.id, z.id), (0, 0, 0))
                stations.append({
                    "camera": w.cam.name, "zone": z.name,
                    "staffed": st.staffed, "active": st.active, "online": w.online,
                    "empty_minutes": 0 if st.staffed else int((now - st.last_staffed) // 60),
                    "staffed_pct": _pct(staffed, sampled), "active_pct": _pct(active, sampled),
                    "observed_seconds": int(sampled),
                })
        hours: dict[int, list[float]] = {}
        for minute, sampled, staffed, active in store.station_minutes(today):
            h = cfg.local(minute * 60).hour
            acc = hours.setdefault(h, [0.0, 0.0, 0.0])
            acc[0] += sampled
            acc[1] += staffed
            acc[2] += active
        local = cfg.local(now)
        return jsonify({
            "site": cfg.site_name,
            "time": local.strftime("%H:%M"),
            "date": local.strftime("%A %d %B %Y"),
            "in_shift": cfg.in_shift(local),
            "cameras": cameras,
            "stations": stations,
            "hourly": [{"hour": h, "staffed_pct": _pct(v[1], v[0]), "active_pct": _pct(v[2], v[0])}
                       for h, v in sorted(hours.items())],
            "counts": store.event_counts(today),
        })

    @app.get("/api/events")
    def events():
        days = min(int(request.args.get("days", 1)), 90)
        since = cfg.day_start(time.time()) - (days - 1) * 86400
        rows = store.events(since, limit=min(int(request.args.get("limit", 100)), 500),
                            severity=request.args.get("severity") or None,
                            unreviewed=request.args.get("unreviewed") == "1")
        names = {w.cam.id: (w.cam.name, {z.id: z.name for z in w.cam.zones}) for w in workers}
        for r in rows:
            cam_name, zones = names.get(r["camera"], (r["camera"], {}))
            r["camera_name"] = cam_name
            r["zone_name"] = zones.get(r["zone"], r["zone"])
            r["time"] = cfg.local(r["ts"]).strftime("%d %b %H:%M:%S")
        return jsonify(rows)

    @app.post("/api/events/<int:event_id>/reviewed")
    def reviewed(event_id):
        store.mark_reviewed(event_id)
        return jsonify({"ok": True})

    @app.get("/api/cameras/<cam_id>")
    def camera_info(cam_id):
        w = by_id.get(cam_id) or abort(404)
        return jsonify({"id": w.cam.id, "name": w.cam.name, "zones": [
            {"id": z.id, "name": z.name, "type": z.type, "polygon": z.polygon,
             "idle_alert_minutes": z.idle_alert_minutes, "always_alert": z.always_alert,
             "clip_all": z.clip_all} for z in w.cam.zones]})

    @app.get("/api/cameras/<cam_id>/frame.jpg")
    def frame(cam_id):
        w = by_id.get(cam_id) or abort(404)
        data = w.raw_jpeg if request.args.get("raw") == "1" else w.jpeg
        if not data:
            abort(503)
        return Response(data, mimetype="image/jpeg")

    @app.get("/media/<path:name>")
    def media(name):
        resp = send_from_directory(media_dir, name, conditional=True)
        resp.headers["Cache-Control"] = "private, max-age=86400"
        return resp

    return app


def _pct(part: float, whole: float) -> float | None:
    return round(100 * part / whole, 1) if whole > 0 else None

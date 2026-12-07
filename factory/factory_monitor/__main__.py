"""Run with:  python -m factory_monitor --config config.yaml"""
from __future__ import annotations

import argparse
import logging
import threading
import time

from .camera import CameraWorker
from .config import load_config
from .store import Store
from .web import create_app

log = logging.getLogger("factory_monitor")


def janitor(cfg, store, stop: threading.Event) -> None:
    """Delete events, clips and stats older than retention_days (checked hourly)."""
    media = cfg.storage_dir / "media"
    while not stop.is_set():
        cutoff = time.time() - cfg.retention_days * 86400
        for name in store.purge(cutoff):
            (media / name).unlink(missing_ok=True)
        for f in media.glob("*"):
            if f.is_file() and f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)
        stop.wait(3600)


def main() -> None:
    p = argparse.ArgumentParser(description="Factory camera monitor")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    store = Store(cfg.storage_dir / "monitor.db")
    workers = [CameraWorker(cam, cfg, store) for cam in cfg.cameras]
    for w in workers:
        w.start()
    stop = threading.Event()
    threading.Thread(target=janitor, args=(cfg, store, stop), daemon=True).start()

    log.info("Dashboard: http://%s:%d  (user: %s)", cfg.web_host, cfg.web_port, cfg.username)
    app = create_app(cfg, store, workers)
    try:
        from waitress import serve
        serve(app, host=cfg.web_host, port=cfg.web_port, threads=8)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for w in workers:
            w.stop()
        for w in workers:
            w.join(timeout=10)


if __name__ == "__main__":
    main()

# Factory monitor

Watches the factory's existing CCTV cameras and gives a dashboard (works on an iPad or phone) showing:

- **Stations.** For each work station you outline on the camera picture: whether someone is there now, whether there is movement (sewing, handling cloth), the % of shift time it was staffed and active, and a warning when a station has been empty too long.
- **Exits.** Every passage through a door you mark. An **alert with a 10‑second video clip** is raised when the person carries a bag, backpack or case, or passes outside working hours.
- **Restricted areas** (stock rooms, finished-goods store). An alert with a clip when someone enters outside working hours, or at any time if you choose.
- **Review list.** Alerts stay in "To review" until a manager watches the clip and marks them reviewed.

It does **not** recognise faces or identify individuals. People get temporary numbers (#12) that are forgotten once they leave the picture. Because it does no biometric processing, it doesn't need the prior authorisation that Moroccan Law 09-08 requires for face recognition. The other obligations still apply (see *Legal checklist*). It also keeps the numbers honest: they describe stations and lines, so they show where the factory loses time.

## What's needed at the factory

| | Small pilot (1–8 cameras) | Whole factory (20–60 cameras) |
|---|---|---|
| Computer | Any recent PC, 16 GB RAM | PC with an Nvidia GPU (RTX 3060 12 GB or better), 32 GB RAM |
| Disk | 256 GB SSD | 1 TB SSD (clips are kept 30 days by default) |
| Network | Wired to the same network as the cameras or NVR | Same |
| OS | Windows 10/11 or Ubuntu | Same |

Each camera is analysed 5 times a second, which is plenty for people walking and working.

## Install (for the technician)

1. Install **Python 3.11 or newer** from python.org (on Windows, tick "Add Python to PATH").
   With an Nvidia GPU, first install PyTorch with CUDA as shown at https://pytorch.org/get-started/locally/.
2. Download this repository and open a terminal in the `factory` folder:

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate      Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Try the demo first** (no cameras needed):

   ```bash
   ./demo/get_demo_videos.sh          # Windows: download the two files listed in it into demo/videos/
   python -m factory_monitor --config config.demo.yaml
   ```

   Open http://localhost:8080 (user `admin`, password `demo-only-password`).

4. **Connect the real cameras.** Copy `config.example.yaml` to `config.yaml`, set a strong `web.password`, and add each camera's RTSP address:

   | Brand | RTSP address (sub-stream, lighter on the network) |
   |---|---|
   | Hikvision / HiLook | `rtsp://USER:PASS@IP:554/Streaming/Channels/102` (camera 2 on an NVR: `202`, and so on) |
   | Dahua / Imou | `rtsp://USER:PASS@IP:554/cam/realmonitor?channel=1&subtype=1` |
   | Other | Search "<brand> RTSP URL"; test it in VLC (Media → Open Network Stream) |

   Then start it: `python -m factory_monitor --config config.yaml`

5. **Draw the zones.** On the dashboard, under each camera, tap **Edit zones**. Outline each station, door and stock room *at floor level*, copy the generated text into that camera's `zones:` in `config.yaml`, and restart.

6. **Start automatically.** On Windows, use Task Scheduler ("At startup", run `.venv\Scripts\python.exe -m factory_monitor --config config.yaml` in this folder). On Linux, use a systemd service.

## Opening the dashboard on an iPad

- **Inside the factory:** connect the iPad to the factory Wi‑Fi and open `http://<PC address>:8080` (for example `http://192.168.1.20:8080`). Use *Share → Add to Home Screen* to make it an app icon.
- **From home:** install [Tailscale](https://tailscale.com) (free) on the PC and the iPad, then open `http://<pc-name>:8080`. **Do not** open port 8080 on the router to the internet.

## Settings worth knowing (`config.yaml`)

| Setting | What it does |
|---|---|
| `shifts` | Working hours. Station % counts only these hours; exits and restricted areas alert outside them. Night shifts like `22:00`–`06:00` work. |
| `idle_alert_minutes` (station) | Warn when a station is empty this long during a shift. |
| `clip_all: true` (exit) | Save a clip for *every* passage, not only flagged ones. |
| `always_alert: true` (restricted) | Alert on any entry, even during working hours. |
| `carry_classes` | What counts as "carrying something out". |
| `retention_days` | Clips, pictures and statistics older than this are deleted automatically. |
| `model` | `yolo11n.pt` (fast) or `yolo11s.pt` (more accurate, needs a GPU). |

## Legal checklist (Morocco, Law 09-08)

The system is designed to stay within the law, but the factory still has to:

- [ ] **Declare** the video surveillance to the CNDP (www.cndp.ma) before going live, stating its purposes: security of goods, organisation of production.
- [ ] **Inform workers** in writing, and put up signs at entrances and in filmed areas saying cameras are in use, why, and who to contact.
- [ ] Keep cameras off toilets, changing rooms, prayer and rest areas.
- [ ] Keep recordings only as long as needed (`retention_days`, 30 by default), and limit dashboard access to managers who need it.
- [ ] **Do not add face recognition** or identify individuals without the CNDP's prior authorisation.

## Limits of this prototype, and next steps

- **Bags, not suits.** The standard model recognises backpacks, handbags and suitcases, but not a folded suit or a garment bag. **Next step:** record a few hours of footage at the exits, label it, and train a custom model with classes like `suit` and `garment_bag` (add them to `carry_classes`).
- **"Active" means movement in the station area.** It can't tell sewing from chatting. Treat low numbers as a question to ask the line supervisor, not proof.
- **Most reliable theft control:** RFID or barcode tags on finished suits with a reader at the exits. The cameras then provide the evidence. This can be connected to the alerts later.
- **Most reliable productivity measure:** bundle tickets scanned at each operation. Pieces per hour per line can be shown on the same dashboard.

## Development

```bash
pip install pytest
python -m pytest tests
```

Layout: `factory_monitor/config.py` (settings), `camera.py` (video, detection, zone rules), `clips.py` (MP4 clips), `store.py` (SQLite), `web.py` + `static/` (dashboard).

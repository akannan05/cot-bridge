# AGENTS.md — CoT Edge Bridge

## Mission

Build `cot-bridge`, a Dockerized edge gateway that turns GPS positions and object detections into
**Cursor on Target (CoT)** events and streams them over UDP to ATAK/WinTAK. Everything runs on a
laptop with **no hardware**. Hardware is replaced by simulation:

| Real thing | Simulated with |
| --- | --- |
| GPS receiver | GPX track replayed as NMEA sentences |
| Camera | Video file (or laptop webcam) |
| ARM edge device | Multi-arch Docker image (`linux/arm64`) run under QEMU and in CI |
| Mesh radio link | `tc netem` container adding loss, latency, jitter |
| TAK device | WinTAK, ATAK in the Android emulator, or the built-in Leaflet web map |

This is a portfolio project for an edge-software applications engineering role. Code quality,
tests, docs and measured results matter as much as features.

## Hard rules

1. **Write the CoT encoder and UDP transport ourselves.** Do not depend on `pytak`, `takproto`,
   `cotproxy` or similar libraries for core logic. They may be read as references only.
2. Python 3.11+, asyncio, full type hints, `ruff` + `mypy --strict` clean, `pytest` green.
3. No real hardware assumptions in default config. Every input must have a simulated mode that
   is the default.
4. Never claim something runs on a Raspberry Pi/Jetson in docs; say "multi-arch / ARM64-ready".
5. Record real measured numbers only. Never invent metrics in the README.
6. Small, reviewable commits per milestone. Each milestone ends with tests passing. Never commit
   without the author's review. Commits are made under the author's git identity.

## Architecture

Single asyncio service, pluggable stages, one data path:

```
inputs (gps_sim, detector) -> normalizer -> Track -> geo (detections) -> cot encoder -> transport (UDP)
                                                              \-> web (FastAPI: /healthz, /metrics, Leaflet map via WebSocket)
```

1. **Inputs**
   - `gps_sim`: replays `data/sf_drive.gpx` as NMEA `$GPGGA`/`$GPRMC` at a configurable 1–10 Hz.
     `nmea.py` parses NMEA (also usable later with a real serial GPS); reject malformed sentences
     with checksum validation, never crash.
   - `detector`: YOLO (`models/yolo11n.onnx`) via **ONNX Runtime** (CPU EP) on
     `data/sf_drive.hevc` or webcam. The video and the GPX track were recorded together and replay
     in step. `data/drives.toml` lists all the drives; the web page can switch between
     them. Letterbox preprocessing, NMS, class + confidence output.
2. **Track model** (`track.py`): frozen dataclass — `uid, callsign, cot_type, lat, lon, hae, ce,
   le, course, speed, timestamp, remarks`.
3. **Geolocation** (`geo.py`): the camera is mounted at the current simulated GPS position with
   configurable heading, height above ground, pitch and horizontal FOV. Project each bounding
   box's bottom-center pixel onto flat ground (pinhole model) → bearing + range → WGS84 lat/lon
   (use a proper destination-point formula on the WGS84 ellipsoid or haversine; document which).
   Track IDs: simple IoU tracker so markers keep stable `uid`s across frames.
4. **CoT encoder** (`cot.py`): build `<event>` XML (see spec below) with ISO-8601 UTC times
   (`YYYY-MM-DDTHH:MM:SS.sssZ`). Use `xml.etree.ElementTree`; escape all text.
5. **Transport** (`transport.py`): async UDP sender supporting multicast (default
   `239.2.3.1:6969`, configurable TTL and interface) and unicast (default port `4242`). Per-uid
   rate limiting, heartbeat for the bridge's own position, `t-x-d-d` delete when a track is lost,
   repeated because UDP can lose it.
6. **Web/ops** (`web/`): FastAPI with `/healthz` (last GPS fix age, detector FPS), `/metrics`
   (Prometheus text: msgs sent, send rate, drops, latency histogram), and `/` serving a Leaflet
   map fed by a WebSocket of the same tracks. Structured JSON logging.
7. **Link emulation** (`netem/`): a container that relays UDP from the bridge to the viewer
   through an interface shaped by `tc qdisc ... netem`. Profiles in YAML: `good` (0% loss,
   20 ms), `degraded` (5% loss, 150 ms ± 50 ms), `bad` (20% loss, 500 ms ± 150 ms).

Config: `config.yaml` with every field overridable by env var (`COTBRIDGE_*`), validated with
pydantic.

## CoT spec (what we emit)

```xml
<event version="2.0" uid="cotbridge-01" type="a-f-G-U-C"
       time="2026-12-19T20:00:00.000Z" start="2026-12-19T20:00:00.000Z"
       stale="2026-12-19T20:01:00.000Z" how="m-g">
  <point lat="34.0689" lon="-118.4452" hae="90.0" ce="5.0" le="10.0"/>
  <detail>
    <contact callsign="EDGE-1"/>
    <track course="270.0" speed="1.2"/>
    <remarks>person 0.87</remarks>
  </detail>
</event>
```

| Item | Value |
| --- | --- |
| Bridge self position | `type="a-f-G-U-C"`, `how="m-g"` |
| Detection marker | `type="a-u-G"` (unknown ground); `how="m-p"` (derived); class + confidence in `<remarks>` |
| Remove marker | `type="t-x-d-d"` with `<link uid="..."/>` of the removed track |
| Unknown accuracy | `ce`/`le` = `9999999.0` |
| Stale | `time + stale_seconds` (default 60 s self, 15 s detections); must be > start |
| Multicast | `239.2.3.1:6969` UDP |
| Unicast | `<host>:4242` UDP |

References (read-only): FreeTAKServer CoT format docs, snstac/pytak + cotproxy source, MITRE CoT
overview.

## Milestones (do in order; each has acceptance criteria)

| # | Milestone | Done when |
| --- | --- | --- |
| 1 | Repo scaffold, `Track`, CoT encoder + pytest | Encoder output parses, matches spec fields, stale > start, times are UTC ISO-8601 |
| 2 | GPS sim + NMEA parser + UDP transport | `tcpdump -i lo udp port 6969` shows events at configured rate; malformed NMEA test passes |
| 3 | Viewer path | Leaflet map shows the marker walking the GPX route; README documents WinTAK and ATAK-emulator setup (`adb emu redir add udp:4242:4242`) |
| 4 | Detector + geolocation + IoU tracker | Detections from `sf_drive.hevc` appear as `a-u-G` markers in plausible positions; lost tracks send `t-x-d-d`; geo math unit-tested against hand-computed points |
| 5 | Docker + multi-arch + CI | `docker compose up` runs the full demo; `docker buildx build --platform linux/amd64,linux/arm64` succeeds; GitHub Actions runs tests on both arches (arm64 via QEMU) and pushes to GHCR |
| 6 | netem link emulation | `make linktest PROFILE=good|degraded|bad` runs a 5-min replay and writes `results/linktest.md` with delivery rate, p50/p95 marker lag, time-to-clear for lost tracks |
| 7 | README + demo GIF | A new user can run the demo from the README alone |

## Repo layout

```
cot-bridge/
  cotbridge/
    __main__.py  app.py   # asyncio entrypoint, wires stages from config
    config.py             # pydantic settings (yaml + env)
    drives.py             # the recorded drives, and switching between them
    track.py              # the data model shared by every stage
    normalizer.py  position.py      # GPS fixes -> own Track
    detection_runner.py  vision.py  # runs the detector in its own thread
    detections.py  tracker.py  geo.py  # boxes -> IoU tracks -> ground positions
    cot.py                # CoT encoder
    transport.py          # UDP, rate limits, heartbeat, deletes
    preview.py            # camera view for the web page
    metrics.py  logs.py
    inputs/               # gps_sim.py, nmea.py, detector.py
    web/                  # FastAPI server, WebSocket feed, static Leaflet page
  netem/                  # link emulation: relay, link test, analysis, profiles.yaml
  scripts/                # fetch_assets.py, add_drive.py, benchmark.py, evaluate_cutoff.py
  tests/
  data/                   # drives.toml and one GPX per drive; videos are fetched, not committed
  models/README.md        # about the detection model, which is also fetched
  results/                # linktest and benchmark outputs
  docs/demo.gif
  Dockerfile  docker-compose.yml  Makefile  config.example.yaml
  .github/workflows/ci.yml
  README.md  AGENTS.md
```

## Commands (make these work)

```
make install          # uv sync --extra dev
make lint             # ruff check, ruff format --check, mypy --strict cotbridge netem
make test             # pytest -q
make run DRIVE=sf_drive  # python -m cotbridge --config config.example.yaml
make build-multiarch  # docker buildx build --platform linux/amd64,linux/arm64 -t cot-bridge .
make linktest PROFILE=degraded
make benchmark        # CPU use, latency and top speed, inside the Docker image
make evaluate-cutoff  # accuracy of placing objects cut off by the side of the picture
```

## Metrics to capture (into README "Results")

- Sustained CoT messages/sec and CPU % (amd64 native, arm64 under QEMU — label it as emulated).
- Detector FPS with ONNX Runtime on the laptop CPU.
- Detection-to-send latency (p50/p95).
- Delivery rate and marker lag per netem profile.
- arm64 image size.

## Definition of done

- All 7 milestones meet their criteria; `make lint test` clean; CI green on both arches.
- README: one-paragraph pitch, architecture diagram (ASCII or Mermaid), quick start, config
  reference, viewer setup, results table with real numbers, demo GIF, limitations
  (flat-ground assumption, simulated inputs, no real radio).
- No secrets, no large binaries committed (fetch model and video via script if > 20 MB).

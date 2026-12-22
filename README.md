# CoT Edge Bridge

An edge gateway that turns GPS positions and camera detections into Cursor on Target (CoT) events
and streams them over UDP to TAK clients such as ATAK and WinTAK. It needs no hardware: it
replays real one-minute drives in and around San Francisco, with GPS and dashcam video that were
recorded together.

![The web page: a night drive, then a live switch to a busy street, with detected cars on the map](docs/demo.gif)

The default drive in WinTAK, received as CoT over UDP. `EDGE-1` is the vehicle, and the yellow markers
are the cars that its camera detects:

![WinTAK: EDGE-1 drives up a street on satellite imagery, with yellow markers for the cars around it](docs/wintak.gif)

- **Encoder and transport written from scratch**, without a TAK library: CoT XML, multicast and unicast
  UDP, rate limits, and deletes that survive a lossy link.
- **Camera to map**: YOLO11n finds vehicles and people, and each one is placed on the map using the
  camera geometry, with an estimated error.
- **Tested with WinTAK**, and on an emulated radio link with up to 20% loss. See [Results](#results).
- **Runs in Docker** on amd64 and is ARM64-ready. CI tests both.

## Quick start

Requires [Docker](https://docs.docker.com/get-docker/) with Compose.

```
git clone https://github.com/akannan05/cot-bridge.git
cd cot-bridge
docker compose up
```

This pulls the published image, downloads the detection model and the recorded drives, and starts the
bridge. The web interface is then available at `http://localhost:8080`. It provides:

- a live map of the vehicle and the objects detected around it
- the camera view, with detections outlined
- a **Drive** menu for switching between recordings
- a metrics panel with message rates, latency and detector speed

The same markers can be displayed in a TAK client. See [Viewing in WinTAK or ATAK](#viewing-in-wintak-or-atak).

### What the image includes

`ghcr.io/akannan05/cot-bridge` is published for `linux/amd64` and `linux/arm64`.

| Component | Details |
| --- | --- |
| Bridge | GPS simulator, object detector, tracker, CoT encoder and UDP transport |
| Web interface | Live map, camera view, metrics, and the health and Prometheus endpoints |
| Runtime | Python 3.12, ONNX Runtime (CPU) and OpenCV. No GPU is needed |
| Sample data | GPS tracks and camera settings for six recorded drives |

The detection model and the drive videos are not part of the image. Compose downloads them into a volume
on first start, so later starts reuse them. The bridge runs as an unprivileged user, and Compose gives
it a read-only file system.

### Without Docker

Requires [uv](https://docs.astral.sh/uv/) and `make`.

```
make install
make run
```

CoT then goes to the standard TAK multicast group, `239.2.3.1:6969`, on the loopback interface only.
Nothing leaves your machine until you change that. To see the events:

```
sudo tcpdump -i lo -n -A udp port 6969
```

## How it works

```mermaid
flowchart LR
    gpx[GPX track] --> gps[GPS simulator] -- NMEA --> parse[NMEA parser] --> own[Own position]
    video[Video or webcam] --> yolo[YOLO11n<br>ONNX Runtime] --> iou[IoU tracker] --> geo[Ground projection]
    own --> geo
    own --> pub[Publisher<br>rate limits, heartbeat, deletes]
    geo --> pub
    pub --> cot[CoT encoder] -- UDP --> tak[WinTAK / ATAK]
    pub --> web[Web page<br>map, camera, metrics]
```

Everything runs in one asyncio process. Video decoding and detection have their own thread, and skip
frames if they fall behind. The GPS track and the video replay on one clock, so they stay in step.

## Configuration

[`config.example.yaml`](config.example.yaml) lists every setting with its default. Any of them can
be overridden with an environment variable named `COTBRIDGE_<SECTION>__<FIELD>`:

```
COTBRIDGE_GPS__RATE_HZ=10 make run
```

## Docker

| Task | Command |
| --- | --- |
| Use another port for the web interface | `WEB_PORT=8081 docker compose up` |
| Send CoT to another device | `TAK_HOST=<address> docker compose up` |
| Update to the latest image | `docker compose pull` |
| Build from source | `docker compose up --build` |
| Stop and remove the containers | `docker compose down` |

By default, CoT is sent to UDP port 4242 on the computer running Docker. If Docker Engine runs inside
WSL2, without Docker Desktop, that is the WSL machine. To reach WinTAK on Windows from there:

```
TAK_HOST=$(ip route show default | awk '{print $3}') docker compose up
```

`make build-multiarch` builds the image for both architectures. It creates a separate builder named
`cot-bridge`, which comes with the QEMU emulator that Docker's default builder may lack. Remove it with
`docker buildx rm cot-bridge`. CI runs the tests on both architectures, with ARM64 emulated. Tests that
check timing are skipped there, because emulation is too slow for them.

## Drives

Each drive has a video and the GPS track that was recorded with it. Switch between them at any time with
the **Drive** menu in the web interface. TAK clients follow along. `DRIVE` sets the one to start with:

```
DRIVE=night_city docker compose up
make run DRIVE=night_city
```

| Drive | Scene |
| --- | --- |
| `sf_drive` | Wide city street (the default) |
| `city_turns` | City streets with tram tracks and sharp turns |
| `busy_street` | Street with shops and parked cars |
| `stop_and_go` | Queuing traffic |
| `night_city` | City at night. Cars far from street lights are often missed |
| `highway` | Fast, hilly highway |

Each video is 37 MB. With Docker, the first drive is downloaded before the bridge starts, and the others
in the background. Without it, `make assets DRIVE=all` downloads them all. The menu offers a drive once
its video is there. It is hidden when the bridge uses a webcam or your own recording.

Selecting a drive also sets the camera angles, which were worked out from each recording. To add another
of the 2019 one-minute recordings in comma2k19, give its name, the recording and a description:

```
uv run python scripts/add_drive.py my_drive "Chunk_2/b0c9d2329ad1606b|2018-11-03--15-05-15/5" "A sunny street"
```

Prefer recordings from the car `b0c9d2329ad1606b`. The camera height was only measured for that one.

## Results

Measured on a laptop with an Intel Core Ultra 9 275HX, under WSL2, with other programs running.
`make benchmark` repeats the first table on your machine. All runs are in
[results/benchmark.json](results/benchmark.json).

| On amd64 | Median of 3 runs |
| --- | --- |
| Video frame to CoT sent, p50 / p95 | 33 / 38 ms |
| Detector, top speed | 30 fps (the video needs 20) |
| CoT messages, top speed | 18,700 per second (the demo sends about 21) |
| CPU use during the demo | 124% of one core |
| Memory during the demo | 211 MB |

| Docker image | Download | On disk |
| --- | --- | --- |
| amd64 | 167 MB | 479 MB |
| arm64 | 140 MB | 399 MB |

The arm64 image is built and tested in CI under QEMU emulation. It has not been run on real ARM hardware,
so there are no speed figures for it. Emulation is no guide: the detector manages 0.2 fps under QEMU.

### On a bad radio link

`make linktest PROFILE=bad` replays a drive for 5 minutes over an emulated radio link, and compares what
was sent with what arrived. It needs Docker. Loss and delay come from `tc netem`, so this is not a real
radio. With the default drive:

| Profile | One-way link | Delivered | Marker lag p50 / p95 | Time to clear p50 / p95 | Deleted markers that lingered |
| --- | --- | --- | --- | --- | --- |
| `good` | 0% loss, 20 ms | 100.0% | 53 / 59 ms | 0.02 / 0.02 s | 0 of 712 |
| `degraded` | 5% loss, 150 ± 50 ms | 94.5% | 178 / 229 ms | 0.15 / 0.20 s | 0 of 708 |
| `bad` | 20% loss, 500 ± 150 ms | 79.7% | 522 / 666 ms | 0.52 / 1.63 s | 3 of 675 |

A lost position is soon replaced by the next one, but a lost delete leaves its marker on the map until it
goes stale, up to 15 seconds later. Each delete is therefore sent three times, one second apart. Without
the repeats (`detection.delete_repeats: 0`), the same test gave:

| Profile | Time to clear p50 / p95 | Deleted markers that lingered |
| --- | --- | --- |
| `degraded` | 0.15 / 13.46 s | 37 of 691 |
| `bad` | 0.54 / 13.91 s | 127 of 645 |

The price is about 30% more traffic on this drive, where 2.4 markers are deleted every second: 21
messages per second instead of 16.

The figures assume a simple viewer. [results/linktest.md](results/linktest.md) has the details, and the
profiles are in [netem/profiles.yaml](netem/profiles.yaml).

## Detection

YOLO11n runs on the CPU through ONNX Runtime. Objects are followed from frame to frame, projected
onto the ground and sent as unknown-ground (`a-u-G`) markers. When one leaves the view, its marker is
deleted.

In the camera view, yellow boxes are objects on the map and gray ones cannot be placed. Only the part
of the picture between `detection.view_top` and `view_bottom` is searched, and the rest is darkened.
The defaults suit the sample video: they skip the sky and the hood. On its first 30 seconds this
cut CPU time by about 40% and still found 96% of the objects that a full search did.

To use a webcam, set `detection.source` to its index, set `view_top` and `view_bottom` to 0 and 1, and
describe how it is mounted under `camera`: direction, pitch, height and field of view. Positions are only
as good as those numbers.

To replay your own recording, set `detection.source` and `gps.gpx_path` to a video and a GPX track that
start at the same moment. The GPX needs a time and an elevation for every point.

### How accurate are the positions?

Each marker carries an estimated error (`ce`), which grows quickly with distance: about 6 m at 20 m,
and 13 m at 35 m, including 5 m for GPS. It assumes that the viewing direction is known to within
0.8°.

The camera settings for the sample drive come from the recording itself:

- Field of view: from the published focal length.
- Pitch and yaw: from the recorded camera orientation, compared with the direction of travel.
- Height: 1.45 m, the value that best keeps parked cars in place on the map while driving past. This
  is an estimate. Individual cars gave values from about 1.1 m to 1.8 m.

The 0.8° comes from comparing camera distances with the vehicle's radar for moving cars, which is a
small sample of 125 sightings. Slopes and suspension movement account for much of it.

### Objects at the side of the picture

When an object is cut off by the side of the picture, the centre of its box is out of view. Its full
width is then worked out from the height of its box, and from the shape the box had when the object
was last fully in view. An object that has never been fully in view is given a typical shape: cars
are 1.42 times as wide as they are high, and people 0.42 times, the medians on the six drives. Other
objects are not placed while cut off, and neither is anything with less than 40% of its width in view.

`make evaluate-cutoff` tests this. It hides the outer quarter of each side of every frame, places the
objects that are cut off by that narrower view, and compares them with where the full picture places
them. On the six drives it found 1,953 such sightings. The median error was 0.57 m and the 95th
percentile 2.53 m, mostly in range, because the nearest part of the object is often out of view.
97.7% of the errors were within the estimated error from the camera's aim alone, so `ce` is not made
any larger. The results are in [results/cutoff.json](results/cutoff.json).

Placing these objects raises the share of sightings that are put on the map from 52.0% to 64.2%, and
the number of objects that ever appear on the map from 437 to 469.

## Endpoints

| Path | Purpose |
| --- | --- |
| `/` | Live map and metrics |
| `/ws` | WebSocket feed behind the page (same-origin pages only) |
| `/ws/video` | WebSocket feed for the camera view. Turn it off with `web.video: false` |
| `/healthz` | For container health checks: 200 while GPS fixes are arriving, otherwise 503 |
| `/metrics` | For Prometheus: the same numbers as the metrics panel |

The web interface has no authentication: anyone with access can watch the camera view and switch drives.
It is therefore only reachable from the local machine by default. Change `web.host` only on a trusted
network.

## Viewing in WinTAK or ATAK

> Tested with WinTAK-CIV and the Docker demo, using Docker Desktop on Windows. The ATAK steps have not
> been tested yet. Menu names vary by version.

Both use unicast to UDP port 4242, which is more dependable than multicast across virtual
machines and Wi-Fi.

### WinTAK

1. In WinTAK's preferences, open **Manage Inputs** and check that `udp://0:4242` is listed and ticked.
   WinTAK has it by default, under the name `Default`. If it is missing, add it with the address `0`.
   Do not use `0.0.0.0`: WinTAK takes that for a multicast group and never opens the port.
2. Allow WinTAK through Windows Firewall for inbound UDP.
3. Start the bridge. With Docker Desktop on the same machine, `docker compose up` is enough.
   Without Docker, point the bridge at the Windows machine:

   ```
   COTBRIDGE_TRANSPORT__HOST=<windows-address> make run
   ```

   If the bridge runs in WSL2 on the same machine with default (NAT) networking, the Windows
   address is the WSL gateway:

   ```
   COTBRIDGE_TRANSPORT__HOST=$(ip route show default | awk '{print $3}') make run
   ```

4. Go to `37.721, -122.472` and look for `EDGE-1`.

### ATAK in the Android emulator

1. Install ATAK in an Android emulator and check that it has an enabled input for UDP port `4242`.
2. Forward that port from the host into the emulator:

   ```
   adb emu redir add udp:4242:4242
   ```

3. Start the bridge on the same host, sending to loopback:

   ```
   COTBRIDGE_TRANSPORT__HOST=127.0.0.1 make run
   ```

The forwarded port listens on the host's loopback address only. If the emulator runs on Windows and
the bridge in WSL2, `127.0.0.1` inside WSL2 is a different machine, unless WSL uses
[mirrored networking](https://learn.microsoft.com/windows/wsl/networking#mirrored-mode-networking)
(Windows 11 22H2 or later). The bridge does not run natively on Windows.

### If no marker appears

- Run `sudo tcpdump -i any -n udp port 4242` to confirm that events are leaving the bridge.
- Check the clock on the viewing device. Events expire 60 seconds after they are sent, so a device
  whose clock is ahead by more than that treats them as already stale.

## Limitations

- The inputs are recordings, and the radio link is emulated. No real GPS receiver or radio was used.
- The ground is assumed to be flat and level with the bridge. Positions are wrong on hills.
- Objects beyond 40 m are ignored, because a dashcam is too low to judge longer distances.
- An object cut off by the side of the picture is placed only while at least 40% of it is in view.
  One cut off by the bottom of the searched area is not placed at all.
- Objects are followed by box overlap alone. One that is hidden for over a second comes back as a new
  object, so a row of parked cars produces many short-lived markers.
- A drive repeats every minute, so the vehicle jumps back to the start.

## Development

```
make lint       # ruff and mypy --strict
make test
make linktest   # 5 minutes on an emulated link. PROFILE is good, degraded or bad
make benchmark
make evaluate-cutoff  # placing objects at the side of the picture. Needs every drive
```

## License

The code in this repository is under the [MIT License](LICENSE). The detection model, recordings, map data
and Leaflet have their own terms, listed below. In particular, the YOLO11n model is under AGPL-3.0.

## Credits

- The drives are from [comma2k19](https://github.com/commaai/comma2k19), Copyright (c) 2018 comma.ai,
  under the [MIT License](https://github.com/commaai/comma2k19/blob/master/LICENSE). The videos are
  downloaded, not included. The GPX files in `data/` were derived from it by `scripts/add_drive.py`.
- Map data is © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
- The satellite imagery in the WinTAK recording is from the USGS National Map.
- The detection model is [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO11n, under
  **AGPL-3.0**. It is also downloaded, not included. See [models/README.md](models/README.md).
- The map uses [Leaflet](https://leafletjs.com/) 1.9.4, bundled under its
  [BSD 2-Clause licence](cotbridge/web/static/vendor/leaflet/LICENSE).

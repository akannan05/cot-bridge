# CoT Edge Bridge

An edge gateway that turns GPS positions and camera detections into Cursor on Target (CoT) events
and streams them over UDP to TAK clients such as ATAK and WinTAK. It needs no hardware: the GPS
receiver is simulated by replaying a walk around the UCLA campus, and the camera by a video file.

> Work in progress. Docker images and link emulation are still to come.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and `make`.

```
make install
make run
```

The first run downloads the detection model and a sample video (17 MB).

Open <http://127.0.0.1:8080/> to watch the marker walk the route. The button on
the left edge slides the metrics drawer in and out. Background tiles come from
OpenStreetMap and need internet access; everything else works offline.

By default CoT goes to the standard TAK multicast group, `239.2.3.1:6969`, on the loopback
interface only. Nothing leaves your machine until you change that. To see the events:

```
sudo tcpdump -i lo -n -A udp port 6969
```

## Configuration

[`config.example.yaml`](config.example.yaml) lists every setting with its default. Any of them can
be overridden with an environment variable named `COTBRIDGE_<SECTION>__<FIELD>`:

```
COTBRIDGE_GPS__RATE_HZ=5 make run
```

## Detection

YOLO11n runs on the CPU through ONNX Runtime. Objects are followed from frame to frame, projected
onto the ground and sent as unknown-ground (`a-u-G`) markers. When one leaves the view, its marker is
deleted.

To use a webcam, set `detection.source` to its index, and describe how it is mounted under `camera`:
heading, pitch, height and field of view. Positions are only as good as those numbers.

Known limits:

- The ground is assumed to be flat and level with the bridge. Hills and upper floors give wrong
  positions, and so do objects whose feet are out of frame.
- The sample video was not filmed at UCLA. Detections in it are placed around the simulated walker, so
  they show the mechanism rather than real events there. Its camera geometry is an estimate.
- The small model struggles with steep views. In the sample it takes a car seen from above for a
  cell phone for a few seconds, so that car is picked up late.
- Objects are followed by box overlap alone. One that is hidden for over a second comes back as a new
  object.

## Endpoints

| Path | Purpose |
| --- | --- |
| `/` | Live map and metrics |
| `/ws` | WebSocket feed behind the page (same-origin pages only) |
| `/healthz` | For container health checks: 200 while GPS fixes are arriving, otherwise 503 |
| `/metrics` | For Prometheus: the same numbers as the metrics panel |

There is no login. Keep `web.host` at `127.0.0.1` unless you trust the network.

## Viewing in WinTAK or ATAK

> These steps have not been tested against a real TAK client yet. Menu names vary by version.

Both use unicast to UDP port 4242, which is more dependable than multicast across virtual
machines and Wi-Fi.

### WinTAK

1. In WinTAK's network settings, check that there is an enabled **input** for UDP port `4242`,
   and add one if not.
2. Allow WinTAK through Windows Firewall for inbound UDP.
3. Start the bridge, pointing it at the Windows machine:

   ```
   COTBRIDGE_TRANSPORT__HOST=<windows-address> make run
   ```

   If the bridge runs in WSL2 on the same machine with default (NAT) networking, the Windows
   address is the WSL gateway:

   ```
   COTBRIDGE_TRANSPORT__HOST=$(ip route show default | awk '{print $3}') make run
   ```

4. Find `EDGE-1` in the contacts list and pan to it.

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

## Development

```
make lint    # ruff and mypy --strict
make test
```

## Credits

- The route in `data/ucla_walk.gpx` is generated, not recorded. Paths are
  © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the
  [ODbL](https://opendatacommons.org/licenses/odbl/). Elevations are from the USGS National
  Elevation Dataset.
- The sample video is `person-bicycle-car-detection.mp4` from Intel's
  [sample-videos](https://github.com/intel-iot-devkit/sample-videos), under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is downloaded, not included.
- The detection model is [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO11n, under
  **AGPL-3.0**. It is also downloaded, not included. See [models/README.md](models/README.md).
- The map uses [Leaflet](https://leafletjs.com/) 1.9.4, bundled under its
  [BSD 2-Clause licence](cotbridge/web/static/vendor/leaflet/LICENSE).

# Link test

Written by `make linktest PROFILE=good|degraded|bad`. Do not edit.

| Profile | Drive | Link | Sent | Delivered | Marker lag p50 / p95 | Position age p50 / p95 | Time to clear p50 / p95 / max | Cleared only by expiry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| good | sf_drive | 0% loss, 20 ± 0 ms | 6267 in 299 s | 100.0% | 53 / 59 ms | 130 / 230 ms | 0.02 / 0.02 / 0.03 s | 0 of 712 |
| degraded | sf_drive | 5% loss, 150 ± 50 ms | 6328 in 299 s | 94.5% | 178 / 229 ms | 275 / 375 ms | 0.15 / 0.20 / 2.17 s | 0 of 708 |
| bad | sf_drive | 20% loss, 500 ± 150 ms | 6316 in 299 s | 79.7% | 522 / 666 ms | 643 / 943 ms | 0.52 / 1.63 / 13.97 s | 3 of 675 |

- **Link**: one-way loss and delay, emulated with `tc netem`. This is not a real radio.
- **Marker lag**: from the GPS fix or video frame until the position reaches the viewer. Lost
  messages do not count.
- **Position age**: how old the viewer's newest position of the bridge is, at any moment. This does
  include the effect of lost messages.
- **Time to clear**: from the bridge deleting a marker until the viewer stops showing it. If every
  copy of the delete is lost, the marker stays until it goes stale. This is calculated for a simple
  viewer, in which a position that arrives late brings a deleted marker back. TAK clients may
  differ.

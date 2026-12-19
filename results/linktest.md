# Link test

Written by `make linktest PROFILE=good|degraded|bad`. Do not edit.

| Profile | Drive | Link | Sent | Delivered | Deletes delivered | Marker lag p50 / p95 | Position age p50 / p95 | Time to clear p50 / p95 / max | Cleared only by expiry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| good | sf_drive | 0% loss, 20 ± 0 ms | 4856 in 299 s | 100.0% | 100.0% of 697 | 56 / 62 ms | 121 / 221 ms | 0.02 / 0.02 / 0.02 s | 0 of 697 |
| degraded | sf_drive | 5% loss, 150 ± 50 ms | 4951 in 299 s | 95.3% | 94.6% of 717 | 175 / 229 ms | 259 / 359 ms | 0.15 / 13.32 / 14.23 s | 37 of 709 |
| bad | sf_drive | 20% loss, 500 ± 150 ms | 4954 in 299 s | 79.7% | 78.1% of 720 | 523 / 663 ms | 639 / 939 ms | 0.54 / 13.92 / 14.92 s | 150 of 669 |

- **Link**: one-way loss and delay, emulated with `tc netem`. This is not a real radio.
- **Marker lag**: from the GPS fix or video frame until the position reaches the viewer. Lost
  messages do not count.
- **Position age**: how old the viewer's newest position of the bridge is, at any moment. This does
  include the effect of lost messages.
- **Time to clear**: from the bridge deleting a marker until the viewer stops showing it. A marker
  whose delete is lost stays until it goes stale. This is calculated for a simple viewer, in which a
  position that arrives late brings a deleted marker back. TAK clients may differ.

"""CoT Edge Bridge: GPS positions and detections in, Cursor on Target events out."""

import os

# ONNX Runtime reports usage to Microsoft unless this is set before it is first imported.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

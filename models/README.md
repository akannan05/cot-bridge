# Detection model

`make assets` downloads `yolo11n.onnx` here, from the
[Ultralytics release](https://github.com/ultralytics/assets/releases/tag/v8.3.0), and checks its
SHA-256. The file is not committed.

**Licence:** YOLO11 weights are AGPL-3.0. Ultralytics sells a separate licence for uses that the
AGPL does not suit.

To export it yourself, or to use another YOLO11 or YOLOv8 detection model:

```
uvx --from ultralytics yolo export model=yolo11n.pt format=onnx dynamic=True simplify=True
```

`dynamic=True` matters: the bridge sends input in the shape of the video (640x480 for the sample), not a
full square. Point
`detection.model_path` at the result. The class names are read from the file.

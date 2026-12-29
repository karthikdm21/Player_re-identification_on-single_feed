# Single-feed player tracking

A Python tracker for sports footage from one camera. YOLOv8n detects people; motion, jersey colour and texture help associate detections with existing track IDs. The result is an annotated video and a frame-by-frame JSON file.

## Run it

Use Python 3.10 or 3.11. From the project folder, on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --input "path/to/match.mp4" --weights "path/to/yolov8n.pt"
```

Supply a video you have permission to use and **trusted** [YOLOv8n weights from Ultralytics](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt). The code does not require an API key. If you place those files in `data/input_video.mp4` and `models/yolov8n.pt`, you can run `python main.py` without arguments from an activated environment. On macOS or Linux, use `.venv/bin/python` instead.

## Outputs

- `outputs/tracked.mp4`: silent video with boxes and track IDs.
- `outputs/tracks.json`: input dimensions, observed frame rate, processing time, track counts and boxes in pixel coordinates `[left, top, right, bottom]`. Frame numbers start at zero. A null detection count means the detector did not run on that frame.

Use `--output-dir` for a separate run, or `--overwrite` to replace a previous result. Add `--show` for a preview (press **Q** to stop). The default detector interval is three frames; `--stride 1` runs detection on every frame.

On a local 1280x720, 25 fps match clip, all 375 input frames were present in both outputs. The run created 12 track IDs with up to 7 confirmed tracks visible at once. These are tracker counts, not an identity accuracy score.

## Source

`main.py` is the command-line entry point. `player_reid/` contains the tracking, feature extraction and video code. See [how matching works](docs/tracking.md) for thresholds, ID lifetime and limitations. Videos, weights and generated outputs are local files, not part of the source checkout.

```shell
python -m unittest discover -s tests -v
```

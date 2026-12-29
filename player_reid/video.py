import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2

from .tracker import PlayerTracker


def detect_people(model, frame):
    height, width = frame.shape[:2]
    result = model.predict(frame, conf=0.5, classes=[0], imgsz=320, verbose=False)[0]
    boxes = []
    for x1, y1, x2, y2 in result.boxes.xyxy.cpu().numpy():
        box = (max(0, int(x1)), max(0, int(y1)), min(width, int(x2)), min(height, int(y2)))
        if box[0] < box[2] and box[1] < box[3]:
            boxes.append(box)
    return boxes


def annotate(frame, tracks, frame_number):
    for tid, (x1, y1, x2, y2) in tracks.items():
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 210, 0), 2)
        cv2.putText(frame, f"ID {tid}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 210, 0), 2)
    cv2.putText(frame, f"Frame {frame_number} | Players: {len(tracks)}", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)


def track_video(video_path, output_dir, detector, stride=3, show=False, overwrite=False):
    """Write a silent annotated video and its per-frame track log."""
    if stride not in range(1, 31):
        raise ValueError("stride must be between 1 and 30")
    source, target = Path(video_path), Path(output_dir)
    video, report = target / "tracked.mp4", target / "tracks.json"
    if not source.is_file():
        raise ValueError(f"Input video not found: {source}")
    if source.resolve() in (video.resolve(), report.resolve()):
        raise ValueError("Input and output must be different files")
    if not overwrite and (video.exists() or report.exists()):
        raise ValueError("Output already exists; choose another --output-dir or use --overwrite")

    tracker = PlayerTracker()
    frames, peak = {}, 0
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as stage:
        tmp_video, tmp_report = Path(stage) / video.name, Path(stage) / report.name
        capture = cv2.VideoCapture(str(source))
        writer = None
        began = perf_counter()
        try:
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not decode video: {source}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not 0 < fps < float("inf"):
                raise ValueError("Input does not report a valid frame rate")
            height, width = frame.shape[:2]
            writer = cv2.VideoWriter(str(tmp_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (width, height))
            if not writer.isOpened():
                raise ValueError("Could not open MP4 video writer")
            while ok:
                index = len(frames)
                ran = index % stride == 0
                if ran:
                    boxes = detector(frame)
                    tracker.update(index, frame, boxes)
                tracks = tracker.visible(index)
                peak = max(peak, len(tracks))
                frames[index] = {"detector_ran": ran, "detections": len(boxes) if ran else None,
                                 "track_ids": list(tracks), "boxes_xyxy": tracks}
                annotate(frame, tracks, index)
                writer.write(frame)
                if show:
                    cv2.imshow("Player tracking", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                ok, frame = capture.read()
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            if show:
                cv2.destroyAllWindows()

        elapsed = perf_counter() - began
        result = {
            "video_info": {"file": source.name, "width": width, "height": height,
                           "fps": fps, "frames_processed": len(frames)},
            "processing_stats": {"elapsed_seconds": elapsed, "avg_fps": len(frames) / elapsed,
                                 "detection_stride": stride},
            "tracking_stats": {"total_ids_created": tracker.next_id,
                               "max_confirmed_visible": peak},
            "frame_results": frames,
        }
        tmp_report.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        tmp_video.replace(video)
        tmp_report.replace(report)
    return result

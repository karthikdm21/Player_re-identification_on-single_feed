import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Track players in a single sports video.")
    parser.add_argument("--input", type=Path, default=Path("data/input_video.mp4"))
    parser.add_argument("--weights", type=Path, default=Path("models/yolov8n.pt"),
                        help="local, trusted YOLOv8n person-detection weights")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--stride", type=int, default=3, help="run detection every N frames (1-30)")
    parser.add_argument("--show", action="store_true", help="preview the video; Q stops early")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing result")
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"Input video not found: {args.input}")
    if not args.weights.is_file():
        parser.error(f"Model not found: {args.weights}. See the setup steps in README.md.")
    if not 1 <= args.stride <= 30:
        parser.error("--stride must be between 1 and 30")

    from ultralytics import YOLO
    from player_reid.video import detect_people, track_video

    try:
        model = YOLO(str(args.weights))
        result = track_video(args.input, args.output_dir,
                             lambda frame: detect_people(model, frame),
                             args.stride, args.show, args.overwrite)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Tracking failed: {exc}\n")

    info, tracking = result["video_info"], result["tracking_stats"]
    print(f"{info['frames_processed']} frames | {tracking['total_ids_created']} track IDs | "
          f"{tracking['max_confirmed_visible']} peak confirmed tracks")
    print(f"Video: {args.output_dir / 'tracked.mp4'}")
    print(f"JSON:  {args.output_dir / 'tracks.json'}")


if __name__ == "__main__":
    main()

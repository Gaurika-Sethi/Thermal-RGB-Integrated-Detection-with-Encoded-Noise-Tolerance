
import argparse
from pathlib import Path

import cv2
import pandas as pd


def read_frame(cap, frame_number, video_path):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
    success, frame = cap.read()

    if not success:
        raise RuntimeError(
            f"Could not read frame {frame_number} from {video_path}. "
            "Check frame numbering and video length."
        )

    return frame


def resize_tile(image, width=640, height=360):
    """Resize while preserving aspect ratio and adding black padding."""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(image, (new_w, new_h))

    canvas = cv2.copyMakeBorder(
        resized,
        (height - new_h) // 2,
        height - new_h - (height - new_h) // 2,
        (width - new_w) // 2,
        width - new_w - (width - new_w) // 2,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )

    return canvas


def annotate_frame(frame, row, track_id, frame_number, label):
    """Crop around the detection and enlarge it for visual inspection."""

    h, w = frame.shape[:2]

    x1 = int(round(row["x1"]))
    y1 = int(round(row["y1"]))
    x2 = int(round(row["x2"]))
    y2 = int(round(row["y2"]))

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    crop_w = max(240, bw * 6)
    crop_h = max(240, bh * 6)

    left = max(0, cx - crop_w // 2)
    right = min(w, cx + crop_w // 2)
    top = max(0, cy - crop_h // 2)
    bottom = min(h, cy + crop_h // 2)

    crop = frame[top:bottom, left:right].copy()

    # Draw the detection box in crop coordinates.
    bx1 = max(0, x1 - left)
    by1 = max(0, y1 - top)
    bx2 = min(crop.shape[1] - 1, x2 - left)
    by2 = min(crop.shape[0] - 1, y2 - top)

    cv2.rectangle(
        crop,
        (bx1, by1),
        (bx2, by2),
        (0, 255, 0),
        3,
    )

    text = f"{label} | Track {track_id} | Frame {frame_number}"

    cv2.putText(
        crop,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return crop


def create_contact_sheet(
    cap,
    detections,
    from_track,
    to_track,
    cost,
    output_path,
    video_path,
):
    track_a = detections[
        detections["track_id"] == from_track
    ].sort_values("frame")

    track_b = detections[
        detections["track_id"] == to_track
    ].sort_values("frame")

    if track_a.empty or track_b.empty:
        raise ValueError(
            f"Missing detections for merge {from_track} -> {to_track}"
        )

    # Last three observed frames of A.
    frames_a = track_a.tail(3)

    # First three observed frames of B.
    frames_b = track_b.head(3)

    tiles = []

    for _, row in frames_a.iterrows():
        frame_number = int(row["frame"])
        frame = read_frame(cap, frame_number, video_path)

        frame = annotate_frame(
            frame,
            row,
            from_track,
            frame_number,
            "A - END",
        )

        tiles.append(resize_tile(frame))

    for _, row in frames_b.iterrows():
        frame_number = int(row["frame"])
        frame = read_frame(cap, frame_number, video_path)

        frame = annotate_frame(
            frame,
            row,
            to_track,
            frame_number,
            "B - START",
        )

        tiles.append(resize_tile(frame))

    # Arrange as 3 columns x 2 rows.
    rows = []

    for i in range(0, 6, 3):
        rows.append(cv2.hconcat(tiles[i:i + 3]))

    sheet = cv2.vconcat(rows)

    title = (
        f"Merge {from_track} -> {to_track} | Cost: {cost:.3f}"
    )

    cv2.putText(
        sheet,
        title,
        (20, 710),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(output_path), sheet):
        raise RuntimeError(f"Could not save {output_path}")

    return (
        [int(x) for x in frames_a["frame"].tolist()],
        [int(x) for x in frames_b["frame"].tolist()],
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--scene", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--merges", required=True)
    parser.add_argument("--detections", required=True)
    parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()

    video_path = Path(args.video)
    merge_path = Path(args.merges)
    detection_path = Path(args.detections)
    output_dir = Path(args.output_dir)

    if not video_path.exists():
        raise FileNotFoundError(video_path)

    merges = pd.read_csv(merge_path)
    detections = pd.read_csv(detection_path)

    required_merge = {"from_track", "to_track", "cost"}
    required_detection = {
        "frame", "track_id", "x1", "y1", "x2", "y2"
    }

    if not required_merge.issubset(merges.columns):
        raise ValueError("Invalid merge CSV columns")

    if not required_detection.issubset(detections.columns):
        raise ValueError("Invalid detection CSV columns")

    detections["track_id"] = detections["track_id"].astype(int)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"Scene: {args.scene}")
    print(f"Video frames: {total_frames}")
    print(f"Video FPS: {fps}")
    print(f"Selected merges: {len(merges)}")

    review_rows = []

    try:
        for index, merge in merges.iterrows():
            from_track = int(merge["from_track"])
            to_track = int(merge["to_track"])
            cost = float(merge["cost"])

            filename = (
                f"merge_{index + 1:03d}_"
                f"{from_track}_to_{to_track}.jpg"
            )

            output_path = output_dir / filename

            frames_a, frames_b = create_contact_sheet(
                cap,
                detections,
                from_track,
                to_track,
                cost,
                output_path,
                video_path,
            )

            review_rows.append({
                "merge_number": index + 1,
                "from_track": from_track,
                "to_track": to_track,
                "cost": cost,
                "A_frames": str(frames_a),
                "B_frames": str(frames_b),
                "verdict": "",
                "notes": "",
                "contact_sheet": filename,
            })

            print(
                f"[{index + 1}/{len(merges)}] "
                f"Created {filename}"
            )

    finally:
        cap.release()

    review_path = output_dir / f"review_{args.scene}.csv"

    pd.DataFrame(review_rows).to_csv(
        review_path,
        index=False,
    )

    print("\nCONTACT SHEETS COMPLETE")
    print(f"Scene: {args.scene}")
    print(f"Sheets generated: {len(review_rows)}")
    print(f"Review CSV: {review_path}")


if __name__ == "__main__":
    main()

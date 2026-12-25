
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


BOX_COLS = ["x1", "y1", "x2", "y2"]


def calculate_iou_matrix(tracked_boxes, input_boxes):
    """
    Returns pairwise IoU matrix:
    rows = tracked boxes
    columns = original ByteTrack input boxes
    """
    a = tracked_boxes[:, None, :]
    b = input_boxes[None, :, :]

    x1 = np.maximum(a[:, :, 0], b[:, :, 0])
    y1 = np.maximum(a[:, :, 1], b[:, :, 1])
    x2 = np.minimum(a[:, :, 2], b[:, :, 2])
    y2 = np.minimum(a[:, :, 3], b[:, :, 3])

    intersection = (
        np.maximum(0, x2 - x1) *
        np.maximum(0, y2 - y1)
    )

    area_a = (
        np.maximum(0, a[:, :, 2] - a[:, :, 0]) *
        np.maximum(0, a[:, :, 3] - a[:, :, 1])
    )

    area_b = (
        np.maximum(0, b[:, :, 2] - b[:, :, 0]) *
        np.maximum(0, b[:, :, 3] - b[:, :, 1])
    )

    union = area_a + area_b - intersection

    return intersection / np.maximum(union, 1e-12)


def prepare_scene(
    tracked_path,
    input_path,
    output_path,
    scene,
    min_iou=0.30
):
    tracked = pd.read_csv(tracked_path)
    inputs = pd.read_csv(input_path)

    required_tracked = {
        "frame", "track_id", "class_id",
        "confidence", *BOX_COLS
    }

    required_input = {
        "frame", "class_id", "confidence",
        "source", *BOX_COLS
    }

    if not required_tracked.issubset(tracked.columns):
        raise ValueError(
            f"{scene}: missing tracked columns: "
            f"{required_tracked - set(tracked.columns)}"
        )

    if not required_input.issubset(inputs.columns):
        raise ValueError(
            f"{scene}: missing input columns: "
            f"{required_input - set(inputs.columns)}"
        )

    if tracked.duplicated(["frame", "track_id"]).any():
        raise ValueError(f"{scene}: duplicate frame-track pairs")

    if inputs["source"].isna().any():
        raise ValueError(f"{scene}: missing source values")

    if not set(inputs["source"].unique()).issubset(
        {"rgb_only", "thermal_only", "both"}
    ):
        raise ValueError(f"{scene}: unexpected source value")

    tracked = tracked.copy()
    tracked["fusion_type"] = None
    tracked["source_match_iou"] = np.nan
    tracked["source_match_confidence"] = np.nan

    total_assigned = 0
    below_threshold = 0
    missing_frames = []

    input_groups = {
        frame: group.reset_index()
        for frame, group in inputs.groupby("frame")
    }

    for frame, tracked_group in tracked.groupby("frame"):
        input_group = input_groups.get(frame)

        if input_group is None:
            missing_frames.append(int(frame))
            continue

        # Only compare detections of the same class.
        for class_id, tg in tracked_group.groupby("class_id"):
            ig = input_group[
                input_group["class_id"] == class_id
            ]

            if ig.empty:
                continue

            tracked_boxes = tg[BOX_COLS].to_numpy(dtype=float)
            input_boxes = ig[BOX_COLS].to_numpy(dtype=float)

            iou = calculate_iou_matrix(
                tracked_boxes,
                input_boxes
            )
            
            tracked_conf = tg["confidence"].to_numpy(dtype=float)
            input_conf = ig["confidence"].to_numpy(dtype=float)
            
            confidence_diff = np.abs(
                tracked_conf[:, None] - input_conf[None, :]
            )
            
            # A tracked detection should retain its original confidence.
            # Only confidence-compatible pairs are eligible.
            valid = confidence_diff <= 1e-5
            
            # Invalid pairs receive a very high assignment cost.
            cost = np.where(valid, 1.0 - iou, 1e6)
            
            row_indices, col_indices = linear_sum_assignment(cost)
            
            for row_idx, col_idx in zip(row_indices, col_indices):
                if not valid[row_idx, col_idx]:
                    continue
            
                # Keep the existing assignment code below this point.

            for row_idx, col_idx in zip(
                row_indices, col_indices
            ):
                tracked_index = tg.index[row_idx]
                input_row = ig.iloc[col_idx]
                match_iou = float(iou[row_idx, col_idx])

                if match_iou < min_iou:
                    below_threshold += 1
                    continue

                tracked.loc[
                    tracked_index, "fusion_type"
                ] = input_row["source"]

                tracked.loc[
                    tracked_index, "source_match_iou"
                ] = match_iou

                tracked.loc[
                    tracked_index, "source_match_confidence"
                ] = input_row["confidence"]

                total_assigned += 1

    unmatched = tracked["fusion_type"].isna().sum()

    tracked.to_csv(output_path, index=False)

    ious = tracked["source_match_iou"].dropna()

    report = {
        "scene": scene,
        "tracked_rows": int(len(tracked)),
        "assigned_rows": int(total_assigned),
        "unmatched_rows": int(unmatched),
        "assignments_below_iou_threshold": int(below_threshold),
        "tracked_frames_without_input": missing_frames,
        "duplicate_frame_track_pairs": int(
            tracked.duplicated(["frame", "track_id"]).sum()
        ),
        "fusion_type_counts": {
            str(k): int(v)
            for k, v in tracked["fusion_type"].value_counts().items()
        },
        "iou": {
            "min": float(ious.min()) if len(ious) else None,
            "median": float(ious.median()) if len(ious) else None,
            "mean": float(ious.mean()) if len(ious) else None,
            "max": float(ious.max()) if len(ious) else None,
        },
        "output": str(output_path),
    }

    return report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dark-tracked", required=True)
    parser.add_argument("--dark-input", required=True)
    parser.add_argument("--light-tracked", required=True)
    parser.add_argument("--light-input", required=True)
    parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dark_report = prepare_scene(
        args.dark_tracked,
        args.dark_input,
        output_dir / "tracked_dark_stitch_input.csv",
        "dark"
    )

    light_report = prepare_scene(
        args.light_tracked,
        args.light_input,
        output_dir / "tracked_light_stitch_input.csv",
        "light"
    )

    report = {
        "dark": dark_report,
        "light": light_report,
        "fps": 25,
        "frame_rate": 25,
        "track_buffer": 25,
        "max_time_lost": int(25 / 30 * 25),
        "configuration_source": "previously recorded B0 configuration"
    }

    report_path = output_dir / "phase1_audit_report.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print(json.dumps(report, indent=4))
    print("\nPHASE 1 COMPLETE")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
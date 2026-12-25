
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def fit_velocity(group, fps, K, end=False):
    """
    Estimate centre velocity using least-squares regression.

    Returns:
        vx, vy in pixels/second
        speed in body-heights/second
    """
    group = group.sort_values("frame")

    if end:
        sample = group.tail(K)
    else:
        sample = group.head(K)

    frames = sample["frame"].to_numpy(dtype=float)
    cx = ((sample["x1"] + sample["x2"]) / 2).to_numpy()
    cy = ((sample["y1"] + sample["y2"]) / 2).to_numpy()

    if len(sample) < 2:
        return 0.0, 0.0, 0.0, 0.0, False

    # Use seconds as the independent variable.
    t = (frames - frames[0]) / fps

    vx = float(np.polyfit(t, cx, 1)[0])
    vy = float(np.polyfit(t, cy, 1)[0])

    median_height = float(
        np.median(group["y2"] - group["y1"])
    )

    raw_speed = np.hypot(vx, vy) / median_height

    was_capped = raw_speed > 4.0
    
    if was_capped:
        scale = 4.0 / raw_speed
        vx *= scale
        vy *= scale
    
    capped_speed = np.hypot(vx, vy) / median_height
    
    return (
        vx,
        vy,
        float(raw_speed),
        float(capped_speed),
        bool(was_capped)
    )


def extract_tracklets(df, fps):
    required = {
        "frame", "track_id", "x1", "y1", "x2", "y2",
        "confidence", "fusion_type"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.duplicated(["frame", "track_id"]).any():
        raise ValueError("Duplicate (frame, track_id) rows")

    if fps <= 0:
        raise ValueError("FPS must be positive")

    records = []

    for track_id, group in df.groupby("track_id"):
        group = group.sort_values("frame").copy()

        observed = len(group)
        K = min(10, observed)

        heights = group["y2"] - group["y1"]

        if (heights <= 0).any():
            raise ValueError(f"Invalid box height in track {track_id}")

        cx = (group["x1"] + group["x2"]) / 2
        cy = (group["y1"] + group["y2"]) / 2

        first = group.iloc[0]
        last = group.iloc[-1]

        vx_start, vy_start, raw_start, start_speed, start_capped = fit_velocity(
            group, fps, K, end=False
        )
        
        vx_end, vy_end, raw_end, end_speed, end_capped = fit_velocity(
            group, fps, K, end=True
        )

        first_frame = int(group["frame"].iloc[0])
        last_frame = int(group["frame"].iloc[-1])

        records.append({
            "track_id": int(track_id),
            "first_frame": first_frame,
            "last_frame": last_frame,
            "observed": int(observed),
            "span": int(last_frame - first_frame + 1),
            "internal_missing": int(
                last_frame - first_frame + 1 - observed
            ),
            "duration_s": float(
                (last_frame - first_frame) / fps
            ),
            "median_height": float(heights.median()),
            "start_speed_raw_bh_s": raw_start,
            "end_speed_raw_bh_s": raw_end,
            "start_velocity_capped": start_capped,
            "end_velocity_capped": end_capped,
            "start_x": float(cx.iloc[0]),
            "start_y": float(cy.iloc[0]),
            "end_x": float(cx.iloc[-1]),
            "end_y": float(cy.iloc[-1]),

            "start_vx": vx_start,
            "start_vy": vy_start,
            "end_vx": vx_end,
            "end_vy": vy_end,

            "start_speed_bh_s": start_speed,
            "end_speed_bh_s": end_speed,

            "start_fusion_type": str(first["fusion_type"]),
            "end_fusion_type": str(last["fusion_type"]),

            "eligible_endpoint": bool(observed >= 5),
            "status": "eligible" if observed >= 5 else "short"
        })

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fps", type=float, default=25)

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    tracklets = extract_tracklets(df, args.fps)

    output_path = (
        output_dir / f"tracklets_{args.scene}.csv"
    )

    tracklets.to_csv(output_path, index=False)

    report = {
        "scene": args.scene,
        "fps": args.fps,
        "total_tracks": int(len(tracklets)),
        "eligible_tracks": int(
            tracklets["eligible_endpoint"].sum()
        ),
        "short_tracks": int(
            (~tracklets["eligible_endpoint"]).sum()
        ),
        "total_observed_rows": int(
            tracklets["observed"].sum()
        ),
        "median_observations_per_track": float(
            tracklets["observed"].median()
        ),
        "max_start_speed_bh_s": float(
            tracklets["start_speed_bh_s"].max()
        ),
        "max_end_speed_bh_s": float(
            tracklets["end_speed_bh_s"].max()
        ),
        "tracks_above_velocity_cap": int(
            (
                (tracklets["start_speed_bh_s"] > 4.000001) |
                (tracklets["end_speed_bh_s"] > 4.000001)
            ).sum()
        ),
        "output": str(output_path)
    }

    report_path = (
        output_dir / f"tracklet_report_{args.scene}.json"
    )

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print(json.dumps(report, indent=4))
    print(f"\nTRACKLET EXTRACTION COMPLETE: {args.scene}")


if __name__ == "__main__":
    main()

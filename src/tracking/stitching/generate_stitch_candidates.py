
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_CONFIG = {
    "fps": 25,
    "max_gap_seconds": 3.0,
    "sigma0": 0.3,
    "sigma_v": 0.4,
    "motion_chi2_threshold": 9.21,
    "size_log_tolerance": 0.5,
    "size_cost_scale": 0.25,
    "fusion_size_tolerance_multiplier": 2.0,
    "ambiguity_cost_margin": 2.0,
    "min_observations": 5
}


def generate_candidates(tracklets, cfg):
    fps = float(cfg["fps"])
    max_gap_frames = int(round(cfg["max_gap_seconds"] * fps))

    eligible = tracklets[
        tracklets["observed"] >= cfg["min_observations"]
    ].copy()

    eligible = eligible.sort_values(
        ["first_frame", "track_id"]
    ).reset_index(drop=True)

    candidates = []

    for _, a in eligible.iterrows():
        for _, b in eligible.iterrows():

            if a["track_id"] == b["track_id"]:
                continue

            gap_frames = int(
                b["first_frame"] - a["last_frame"]
            )

            # Require a positive gap and no temporal overlap.
            if gap_frames < 1 or gap_frames > max_gap_frames:
                continue

            gap_seconds = gap_frames / fps

            h_a = float(a["median_height"])
            h_b = float(b["median_height"])

            if h_a <= 0 or h_b <= 0:
                continue

            # Predict A's ending position at B's start.
            predicted_x = (
                float(a["end_x"]) +
                float(a["end_vx"]) * gap_seconds
            )

            predicted_y = (
                float(a["end_y"]) +
                float(a["end_vy"]) * gap_seconds
            )

            dx = float(b["start_x"]) - predicted_x
            dy = float(b["start_y"]) - predicted_y

            distance_pixels = float(np.hypot(dx, dy))
            d = distance_pixels / h_a

            variance = (
                cfg["sigma0"] ** 2 +
                (cfg["sigma_v"] * gap_seconds) ** 2
            )

            motion_score = (d ** 2) / variance

            if motion_score > cfg["motion_chi2_threshold"]:
                continue

            rho = h_b / h_a
            log_rho = float(np.log(rho))

            fusion_changed = (
                str(a["end_fusion_type"]) !=
                str(b["start_fusion_type"])
            )

            size_tolerance = cfg["size_log_tolerance"]
            size_cost_scale = cfg["size_cost_scale"]

            if fusion_changed:
                multiplier = cfg[
                    "fusion_size_tolerance_multiplier"
                ]
                size_tolerance *= multiplier

            if abs(log_rho) > size_tolerance:
                continue

            size_score = (log_rho / size_cost_scale) ** 2
            cost = motion_score + size_score

            candidates.append({
                "from_track": int(a["track_id"]),
                "to_track": int(b["track_id"]),
                "gap_frames": gap_frames,
                "gap_s": float(gap_seconds),
                "distance_px": distance_pixels,
                "d": float(d),
                "motion_variance": float(variance),
                "motion_score": float(motion_score),
                "height_A": h_a,
                "height_B": h_b,
                "rho": float(rho),
                "log_rho": log_rho,
                "fusion_changed": bool(fusion_changed),
                "size_tolerance_used": float(size_tolerance),
                "size_score": float(size_score),
                "cost": float(cost)
            })

    result = pd.DataFrame(candidates)

    if result.empty:
        return result

    # Second-best candidate for each A (successor alternatives).
    result["second_best_from_A"] = np.nan

    for track_id, indices in result.groupby("from_track").groups.items():
        costs = result.loc[indices, "cost"].sort_values().to_numpy()

        second = costs[1] if len(costs) >= 2 else np.nan

        result.loc[indices, "second_best_from_A"] = second

    # Second-best candidate for each B (predecessor alternatives).
    result["second_best_into_B"] = np.nan

    for track_id, indices in result.groupby("to_track").groups.items():
        costs = result.loc[indices, "cost"].sort_values().to_numpy()

        second = costs[1] if len(costs) >= 2 else np.nan

        result.loc[indices, "second_best_into_B"] = second

    # Best cost for each A and each B.
    best_from = result.groupby("from_track")["cost"].transform("min")
    best_into = result.groupby("to_track")["cost"].transform("min")

    # A candidate is ambiguous if either endpoint has a close alternative.
    ambiguous_from = (
        result["second_best_from_A"].notna() &
        (
            result["second_best_from_A"] <=
            best_from + cfg["ambiguity_cost_margin"]
        )
    )

    ambiguous_into = (
        result["second_best_into_B"].notna() &
        (
            result["second_best_into_B"] <=
            best_into + cfg["ambiguity_cost_margin"]
        )
    )

    result["ambiguous"] = ambiguous_from | ambiguous_into

    result["second_best_cost"] = result[
        ["second_best_from_A", "second_best_into_B"]
    ].min(axis=1)

    result["ambiguity_reason"] = np.select(
        [ambiguous_from & ambiguous_into, ambiguous_from, ambiguous_into],
        ["both_sides", "successor_alternative", "predecessor_alternative"],
        default="none"
    )

    return result.sort_values(
        ["cost", "from_track", "to_track"]
    ).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fps", type=float, default=25)

    args = parser.parse_args()

    cfg = DEFAULT_CONFIG.copy()
    cfg["fps"] = args.fps

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tracklets = pd.read_csv(input_path)

    candidates = generate_candidates(tracklets, cfg)

    candidate_path = (
        output_dir / f"stitch_candidates_{args.scene}.csv"
    )

    candidates.to_csv(candidate_path, index=False)

    report = {
        "scene": args.scene,
        "configuration": cfg,
        "total_tracklets": int(len(tracklets)),
        "eligible_tracklets": int(
            (tracklets["observed"] >= cfg["min_observations"]).sum()
        ),
        "candidate_pairs": int(len(candidates)),
        "ambiguous_pairs": int(
            candidates["ambiguous"].sum()
        ) if not candidates.empty else 0,
        "unambiguous_pairs": int(
            (~candidates["ambiguous"]).sum()
        ) if not candidates.empty else 0,
        "unique_source_tracks_with_candidates": int(
            candidates["from_track"].nunique()
        ) if not candidates.empty else 0,
        "unique_destination_tracks_with_candidates": int(
            candidates["to_track"].nunique()
        ) if not candidates.empty else 0,
        "output": str(candidate_path)
    }

    report_path = (
        output_dir / f"candidate_report_{args.scene}.json"
    )

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print(json.dumps(report, indent=4))
    print(f"\nCANDIDATE GENERATION COMPLETE: {args.scene}")


if __name__ == "__main__":
    main()

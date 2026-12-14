
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "day2_validation"
OUT.mkdir(parents=True, exist_ok=True)

# Existing project files
TRAJECTORY = ROOT / "outputs/anomly_residuals/light/trajectory_light_B0_fixed.csv"
TRACKED = ROOT / "outputs/anomly_residuals/light/tracked_detections_light_B0_fixed.csv"
FUSED = ROOT / "outputs/fused_detections_light.csv"

RGB_VIDEO = ROOT / "data/raw/RGB_light_vid.mp4"
IR_VIDEO = ROOT / "data/raw/IR_light_vid.mp4"

DARK_H = ROOT / "outputs/calibration/day6_dark/thermal_to_rgb_homography_manual_candidate.npy"
LIGHT_H = ROOT / "outputs/calibration/day6_light/thermal_to_rgb_homography_manual_candidate.npy"

LIGHT_IR_POINTS = ROOT / "outputs/calibration/day6_light/manual_ir_points.csv"
LIGHT_RGB_POINTS = ROOT / "outputs/calibration/day6_light/manual_rgb_points.csv"

CONTRACT_OUT = OUT / "trajectory_light_contract.csv"
REPORT_OUT = OUT / "trajectory_validation_report.txt"
RIG_OUT = OUT / "light_rig_transfer_report.csv"
SYNC_OUT = OUT / "light_sync_report.csv"

FPS_EXPECTED = 25.0
COORDINATE_SPACE = "rgb_pixels_1920x1080"
RGB_WIDTH, RGB_HEIGHT = 1920, 1080
IOU_THRESHOLD = 0.20
MAX_SYNC_LAG = 10


def require_files(paths):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing files:\n" + "\n".join(missing))


def load_video_metadata(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return meta


def box_iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter

    return inter / union if union > 0 else 0.0


def normalize_fusion_type(value):
    s = str(value).strip().lower()

    if s in {"matched", "both", "rgb_ir", "rgb+ir"}:
        return "matched"
    if s in {"rgb_only", "rgb-only", "rgb"}:
        return "rgb_only"
    if s in {"ir_only", "thermal_only", "thermal-only", "ir", "thermal"}:
        return "ir_only"

    return ""


def match_fusion_rows(tracked, fused):
    """
    Associate tracker boxes to fused boxes within each frame.
    Uses greedy one-to-one IoU matching.
    """
    result = [""] * len(tracked)
    ious = [np.nan] * len(tracked)
    unmatched = []

    tracked_groups = tracked.groupby("frame").groups
    fused_groups = fused.groupby("frame").groups

    for frame, track_indices in tracked_groups.items():
        fused_indices = list(fused_groups.get(frame, []))
        track_indices = list(track_indices)

        candidates = []

        for ti in track_indices:
            ta = tracked.loc[ti, ["x1", "y1", "x2", "y2"]].to_numpy(float)

            for fi in fused_indices:
                fb = fused.loc[fi, [
                    "fused_x1", "fused_y1", "fused_x2", "fused_y2"
                ]].to_numpy(float)

                if not np.all(np.isfinite(fb)):
                    continue

                score = box_iou(ta, fb)
                if score >= IOU_THRESHOLD:
                    candidates.append((score, ti, fi))

        candidates.sort(reverse=True)

        used_tracks = set()
        used_fused = set()

        for score, ti, fi in candidates:
            if ti in used_tracks or fi in used_fused:
                continue

            result[tracked.index.get_loc(ti)] = normalize_fusion_type(
                fused.loc[fi, "fusion_type"]
            )
            ious[tracked.index.get_loc(ti)] = score
            used_tracks.add(ti)
            used_fused.add(fi)

        for ti in track_indices:
            if ti not in used_tracks:
                unmatched.append(ti)

    return result, ious, unmatched


def transform_points(H, points):
    p = np.column_stack([points, np.ones(len(points))])
    q = (H @ p.T).T

    if np.any(np.abs(q[:, 2]) < 1e-12):
        raise ValueError("Homography produced points at infinity.")

    return q[:, :2] / q[:, 2:3]


def calculate_motion_series(video_path, H=None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    series = []
    previous = None
    count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if H is not None:
            frame = cv2.warpPerspective(
                frame, H, (RGB_WIDTH, RGB_HEIGHT)
            )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)

        if previous is None:
            motion = 0.0
        else:
            motion = float(
                np.mean(cv2.absdiff(gray, previous))
            )

        series.append(motion)
        previous = gray
        count += 1

    cap.release()
    return np.asarray(series, dtype=float), count


def correlation_at_lag(a, b, lag):
    # Positive lag means IR motion occurs later than RGB motion.
    if lag > 0:
        x, y = a[:-lag], b[lag:]
    elif lag < 0:
        x, y = a[-lag:], b[:lag]
    else:
        x, y = a, b

    n = min(len(x), len(y))
    x, y = x[:n], y[:n]

    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    return float(np.corrcoef(x, y)[0, 1])


def main():
    require_files([
        TRAJECTORY, TRACKED, FUSED,
        RGB_VIDEO, IR_VIDEO,
        DARK_H, LIGHT_H,
        LIGHT_IR_POINTS, LIGHT_RGB_POINTS
    ])

    failures = []
    report = []

    # ------------------------------------------------------
    # A. Read videos
    # ------------------------------------------------------
    rgb_meta = load_video_metadata(RGB_VIDEO)
    ir_meta = load_video_metadata(IR_VIDEO)

    report.append("VIDEO METADATA")
    report.append(f"RGB: {rgb_meta}")
    report.append(f"IR:  {ir_meta}")

    if (rgb_meta["width"], rgb_meta["height"]) != (RGB_WIDTH, RGB_HEIGHT):
        failures.append("RGB video dimensions differ from expected 1920x1080.")

    if rgb_meta["fps"] <= 0 or ir_meta["fps"] <= 0:
        failures.append("Video FPS must be positive.")

    if abs(rgb_meta["fps"] - FPS_EXPECTED) > 0.01:
        failures.append("RGB video FPS differs from expected 25.")

    if abs(ir_meta["fps"] - FPS_EXPECTED) > 0.01:
        failures.append("IR video FPS differs from expected 25.")

    # ------------------------------------------------------
    # B. Load CSVs
    # ------------------------------------------------------
    trajectory = pd.read_csv(TRAJECTORY)
    tracked = pd.read_csv(TRACKED)
    fused = pd.read_csv(FUSED)

    required_trajectory = {
        "frame", "track_id", "x", "y", "vx", "vy", "confidence"
    }
    required_tracked = {
        "frame", "track_id", "x1", "y1", "x2", "y2", "confidence"
    }
    required_fused = {
        "frame", "fused_x1", "fused_y1",
        "fused_x2", "fused_y2", "fusion_type"
    }

    for name, df, required in [
        ("trajectory", trajectory, required_trajectory),
        ("tracked", tracked, required_tracked),
        ("fused", fused, required_fused)
    ]:
        missing = required - set(df.columns)
        if missing:
            failures.append(f"{name} missing columns: {sorted(missing)}")

    if failures:
        raise RuntimeError("\n".join(failures))

    # ------------------------------------------------------
    # C. Validate trajectory/tracked identity correspondence
    # ------------------------------------------------------
    key = ["frame", "track_id"]

    if trajectory.duplicated(key).any():
        failures.append("Duplicate trajectory (frame, track_id) pairs.")

    if tracked.duplicated(key).any():
        failures.append("Duplicate tracked (frame, track_id) pairs.")

    trajectory_keys = set(map(tuple, trajectory[key].to_numpy()))
    tracked_keys = set(map(tuple, tracked[key].to_numpy()))

    missing_in_tracked = trajectory_keys - tracked_keys
    missing_in_trajectory = tracked_keys - trajectory_keys

    if missing_in_tracked or missing_in_trajectory:
        failures.append(
            f"Trajectory/tracked key mismatch: "
            f"{len(missing_in_tracked)} missing tracked, "
            f"{len(missing_in_trajectory)} missing trajectory."
        )

    # ------------------------------------------------------
    # D. Build contract from trajectory + tracked boxes
    # ------------------------------------------------------
    merged = trajectory.merge(
        tracked,
        on=key,
        how="inner",
        suffixes=("_trajectory", "_tracked"),
        validate="one_to_one"
    )

    fusion_types, fusion_ious, unmatched = match_fusion_rows(
        merged.reset_index(drop=True),
        fused.reset_index(drop=True)
    )

    merged = merged.reset_index(drop=True)
    merged["fusion_type"] = fusion_types
    merged["fusion_iou"] = fusion_ious

    contract = pd.DataFrame({
        "frame": merged["frame"],
        "time_s": merged["frame"] / FPS_EXPECTED,
        "track_id": merged["track_id"],

        # Raw tracker coordinates are retained for audit.
        "raw_x1": merged["x1"],
        "raw_y1": merged["y1"],
        "raw_x2": merged["x2"],
        "raw_y2": merged["y2"],

        "score": merged["confidence_tracked"],
        "fusion_type": merged["fusion_type"],
        "fps": FPS_EXPECTED,
        "coordinate_space": COORDINATE_SPACE,

        # Preserve useful motion/residual fields:
        "center_x": merged["x"],
        "center_y": merged["y"],
        "vx": merged["vx"],
        "vy": merged["vy"],
        "prediction_residual_pixels":
            merged.get("prediction_residual_pixels"),
        "normalized_residual": merged.get("normalized_residual"),
        "predicted_height": merged.get("predicted_height"),
        "gap_frames_since_last_match":
            merged.get("gap_frames_since_last_match"),
        "gap_group": merged.get("gap_group"),
        "fusion_iou": merged["fusion_iou"]
    })

    # Clip only the derived contract boxes. Raw tracker coordinates remain
    # unchanged in raw_x1/raw_y1/raw_x2/raw_y2 for reproducibility.
    contract["box_clipped"] = (
        (contract["raw_x1"] < 0) |
        (contract["raw_y1"] < 0) |
        (contract["raw_x2"] > RGB_WIDTH) |
        (contract["raw_y2"] > RGB_HEIGHT)
    )

    contract["x1"] = contract["raw_x1"].clip(0, RGB_WIDTH)
    contract["y1"] = contract["raw_y1"].clip(0, RGB_HEIGHT)
    contract["x2"] = contract["raw_x2"].clip(0, RGB_WIDTH)
    contract["y2"] = contract["raw_y2"].clip(0, RGB_HEIGHT)

    contract.to_csv(CONTRACT_OUT, index=False)

    # ------------------------------------------------------
    # E. Contract validation
    # ------------------------------------------------------
    report.append("\nTRAJECTORY CONTRACT")
    report.append(f"Rows: {len(contract)}")
    report.append(f"Unique tracks: {contract.track_id.nunique()}")

    if contract.empty:
        failures.append("Trajectory contract is empty.")
    else:
        if contract["frame"].isna().any():
            failures.append("Missing frame values.")

        if not np.allclose(
            contract["frame"].to_numpy(float),
            np.round(contract["frame"].to_numpy(float))
        ):
            failures.append("Frame values must be integers.")

        frames = contract["frame"].to_numpy(int)

        if np.any(np.diff(frames) < 0):
            failures.append("Frame indices are not non-decreasing.")

        if frames.min() < 0 or frames.max() >= rgb_meta["frames"]:
            failures.append("Frame indices outside RGB video bounds.")

        if contract.duplicated(key).any():
            failures.append("Contract contains duplicate frame/track pairs.")

        # Validate the clipped contract geometry, while separately reporting
        # how many raw tracker boxes needed clipping.
        valid_geometry = (
            (contract.x1 < contract.x2) &
            (contract.y1 < contract.y2)
        )
        if not valid_geometry.all():
            failures.append(
                f"{int((~valid_geometry).sum())} boxes became degenerate "
                "after clipping."
            )

        bounds_ok = (
            (contract.x1 >= 0) &
            (contract.y1 >= 0) &
            (contract.x2 <= rgb_meta["width"]) &
            (contract.y2 <= rgb_meta["height"])
        )
        if not bounds_ok.all():
            failures.append(
                f"{int((~bounds_ok).sum())} clipped contract boxes remain "
                "outside RGB video bounds."
            )

        clipped_count = int(contract["box_clipped"].sum())
        report.append(f"Raw boxes requiring clipping: {clipped_count}")
        report.append(
            f"Raw boxes within RGB bounds: {len(contract) - clipped_count}"
        )
        report.append(
            f"Contract boxes invalid after clipping: "
            f"{int((~valid_geometry).sum())}"
        )

        if not contract["score"].between(0, 1).all():
            failures.append("Scores outside [0,1].")

        allowed = {"matched", "rgb_only", "ir_only"}
        invalid_types = set(contract.fusion_type.dropna().unique()) - allowed

        if invalid_types or contract.fusion_type.isna().any() or \
           (contract.fusion_type == "").any():
            failures.append(
                f"Invalid or unmatched fusion types: {invalid_types}; "
                f"unmatched fusion rows: {len(unmatched)}."
            )

        if not np.allclose(contract.fps, FPS_EXPECTED):
            failures.append("FPS is not constant at 25.")

        if not (contract.coordinate_space == COORDINATE_SPACE).all():
            failures.append("Incorrect coordinate_space value.")

        expected_time = contract.frame.to_numpy(float) / FPS_EXPECTED
        if not np.allclose(contract.time_s, expected_time, atol=1e-9):
            failures.append("time_s does not equal frame / fps.")

        occupied = contract.frame.nunique()
        empty_fraction = 1.0 - occupied / rgb_meta["frames"]

        report.append(f"Frame range: {frames.min()}–{frames.max()}")
        report.append(f"Video frame count: {rgb_meta['frames']}")
        report.append(f"Frames containing tracks: {occupied}")
        report.append(f"Empty-frame fraction: {empty_fraction:.6f}")
        report.append(f"Fusion rows unmatched: {len(unmatched)}")
        report.append(
            f"Median tracker/fusion IoU: "
            f"{contract.fusion_iou.median():.4f}"
        )

    # ------------------------------------------------------
    # F. Light rig-transfer test
    # ------------------------------------------------------
    Hd = np.load(DARK_H)
    Hl = np.load(LIGHT_H)

    ir_points = pd.read_csv(LIGHT_IR_POINTS)[["x", "y"]].to_numpy(float)
    rgb_points = pd.read_csv(LIGHT_RGB_POINTS)[["x", "y"]].to_numpy(float)

    if len(ir_points) != len(rgb_points) or len(ir_points) < 4:
        failures.append("Invalid Light landmark correspondence count.")
    else:
        dark_projected = transform_points(Hd, ir_points)
        light_projected = transform_points(Hl, ir_points)

        dark_errors = np.linalg.norm(dark_projected - rgb_points, axis=1)
        light_errors = np.linalg.norm(light_projected - rgb_points, axis=1)

        median_width = float((contract.x2 - contract.x1).median())
        threshold = 0.1 * median_width

        rig_results = pd.DataFrame({
            "landmark": np.arange(1, len(ir_points) + 1),
            "dark_matrix_error_px":
                dark_errors,
            "light_matrix_error_px":
                light_errors
        })
        rig_results.to_csv(RIG_OUT, index=False)

        dark_median = float(np.median(dark_errors))
        light_median = float(np.median(light_errors))

        report.append("\nLIGHT RIG TRANSFER")
        report.append(f"Median person-box width: {median_width:.3f}px")
        report.append(f"Proposed acceptance threshold: {threshold:.3f}px")
        report.append(f"Dark H median error: {dark_median:.3f}px")
        report.append(f"Light H median error: {light_median:.3f}px")

        if dark_median > threshold:
            report.append("Dark H transfer: FAIL")
        else:
            report.append("Dark H transfer: PASS")

        if light_median > threshold:
            failures.append("Light H does not meet proposed landmark threshold.")

    # ------------------------------------------------------
    # G. RGB-IR synchronization check
    # ------------------------------------------------------
    report.append("\nMOTION SYNCHRONIZATION")

    rgb_motion, rgb_count = calculate_motion_series(RGB_VIDEO)
    ir_motion, ir_count = calculate_motion_series(IR_VIDEO, Hl)

    rows = []
    for lag in range(-MAX_SYNC_LAG, MAX_SYNC_LAG + 1):
        corr = correlation_at_lag(rgb_motion, ir_motion, lag)
        rows.append({"lag_frames": lag, "correlation": corr})

    sync_df = pd.DataFrame(rows)
    sync_df.to_csv(SYNC_OUT, index=False)

    valid_sync = sync_df.dropna(subset=["correlation"])
    if valid_sync.empty:
        failures.append("Unable to calculate motion-series correlation.")
    else:
        best = valid_sync.loc[valid_sync.correlation.idxmax()]
        zero = valid_sync[valid_sync.lag_frames == 0].iloc[0]

        report.append(f"RGB decoded frames: {rgb_count}")
        report.append(f"IR decoded frames: {ir_count}")
        report.append(f"Best lag: {int(best.lag_frames)} frames")
        report.append(f"Best correlation: {best.correlation:.5f}")
        report.append(f"Zero-lag correlation: {zero.correlation:.5f}")

        if int(best.lag_frames) != 0:
            failures.append(
                f"Motion-series peak is at lag {int(best.lag_frames)}, "
                "not zero."
            )
        else:
            report.append(
                "Synchronization interpretation: zero-lag peak; "
                "supporting evidence, not proof of exact timestamp alignment."
            )

        if rgb_count != rgb_meta["frames"] or ir_count != ir_meta["frames"]:
            report.append(
                "WARNING: decoded frame counts differ from container metadata; "
                "frame-index synchronization remains provisional."
            )

    # ------------------------------------------------------
    # H. Final report
    # ------------------------------------------------------
    report.append("\nFINAL RESULT")

    if failures:
        report.append("STATUS: FAIL")
        report.extend(f"- {f}" for f in failures)
    else:
        report.append("STATUS: PASS")

    REPORT_OUT.write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))

    print("\nOUTPUT FILES:")
    print(CONTRACT_OUT)
    print(REPORT_OUT)
    print(RIG_OUT)
    print(SYNC_OUT)

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()

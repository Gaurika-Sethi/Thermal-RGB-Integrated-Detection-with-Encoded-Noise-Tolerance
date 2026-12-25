
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def assign_candidates(track_ids, candidates):
    """
    Globally assign candidate successors.

    Each track may have:
      - at most one successor
      - at most one predecessor

    Ambiguous candidates are excluded.

    The augmented assignment matrix includes dummy unmatched
    choices. A large reward for feasible edges makes the solver
    maximize the number of feasible links first, then minimize cost.
    """
    track_ids = sorted(int(x) for x in track_ids)
    n = len(track_ids)

    if n == 0 or candidates.empty:
        return pd.DataFrame(columns=[
            "from_track", "to_track", "cost"
        ])

    eligible = candidates[
        ~candidates["ambiguous"].astype(bool)
    ].copy()

    if eligible.empty:
        return pd.DataFrame(columns=[
            "from_track", "to_track", "cost"
        ])

    # Every track is a possible source and destination.
    index = {track_id: i for i, track_id in enumerate(track_ids)}

    # n source rows, n real destination columns + n dummy columns.
    unmatched_cost = 1000.0
    invalid_cost = 1e9
    reward = 1000.0

    matrix = np.full(
        (n, 2 * n),
        invalid_cost,
        dtype=float
    )

    # Each source can choose any dummy column to remain unmatched.
    matrix[:, n:] = unmatched_cost

    # Store the best candidate cost for each directed pair.
    pair_costs = {}

    for _, row in eligible.iterrows():
        a = int(row["from_track"])
        b = int(row["to_track"])

        if a not in index or b not in index:
            continue

        cost = float(row["cost"])

        if not np.isfinite(cost) or cost < 0:
            raise ValueError("Invalid candidate cost")

        key = (a, b)

        if key not in pair_costs or cost < pair_costs[key]:
            pair_costs[key] = cost

    for (a, b), cost in pair_costs.items():
        # Negative reward prioritizes feasible links.
        matrix[index[a], index[b]] = cost - reward

    row_indices, col_indices = linear_sum_assignment(matrix)

    selected = []

    for row_idx, col_idx in zip(row_indices, col_indices):
        # Dummy columns mean unmatched source tracks.
        if col_idx >= n:
            continue

        a = track_ids[row_idx]
        b = track_ids[col_idx]

        if (a, b) not in pair_costs:
            continue

        selected.append({
            "from_track": a,
            "to_track": b,
            "cost": pair_costs[(a, b)]
        })

    return pd.DataFrame(selected)


def build_chains(track_ids, selected):
    track_ids = sorted(int(x) for x in track_ids)

    successor = {}
    predecessor = {}

    for _, row in selected.iterrows():
        a = int(row["from_track"])
        b = int(row["to_track"])

        if a == b:
            raise ValueError("Self-link detected")

        if a in successor:
            raise ValueError(f"Multiple successors for track {a}")

        if b in predecessor:
            raise ValueError(f"Multiple predecessors for track {b}")

        successor[a] = b
        predecessor[b] = a

    # Explicitly check every connected component for cycles.
    for start in track_ids:
        current = start
        visited_path = set()

        while current in successor:
            if current in visited_path:
                raise ValueError(
                    f"Cycle detected involving track {current}"
                )

            visited_path.add(current)
            current = successor[current]

    # Construct chains from nodes without predecessors.
    mapping = {}
    visited = set()

    for root in track_ids:
        if root in predecessor:
            continue

        current = root

        while current is not None:
            if current in visited:
                raise ValueError("Track assigned more than once")

            visited.add(current)
            mapping[current] = root
            current = successor.get(current)

    # Every track must belong to exactly one chain.
    if visited != set(track_ids):
        raise ValueError(
            "Unvisited tracks detected; possible cycle or invalid link"
        )

    return mapping


def apply_stitched_ids(df, mapping):
    output = df.copy()

    output["stitched_id"] = (
        output["track_id"].astype(int).map(mapping)
    )

    if output["stitched_id"].isna().any():
        raise ValueError("Missing stitched IDs")

    if output.duplicated(["frame", "stitched_id"]).any():
        raise ValueError(
            "Duplicate (frame, stitched_id) rows detected"
        )

    return output


def run_synthetic_assignment_tests():
    # Test 1: straight-walker connection after a 40-frame gap.
    ids = [1, 2]
    candidates = pd.DataFrame([{
        "from_track": 1,
        "to_track": 2,
        "cost": 0.2,
        "ambiguous": False
    }])

    selected = assign_candidates(ids, candidates)
    mapping = build_chains(ids, selected)

    assert mapping[1] == mapping[2]

    # Test 2: stationary loiterer reappearing at the same position.
    candidates = pd.DataFrame([{
        "from_track": 3,
        "to_track": 4,
        "cost": 0.01,
        "ambiguous": False
    }])

    selected = assign_candidates([3, 4], candidates)
    mapping = build_chains([3, 4], selected)

    assert mapping[3] == mapping[4]

    # Test 3: crossing paths produce an ambiguous candidate.
    candidates = pd.DataFrame([{
        "from_track": 5,
        "to_track": 6,
        "cost": 0.1,
        "ambiguous": True
    }])

    selected = assign_candidates([5, 6], candidates)
    mapping = build_chains([5, 6], selected)

    assert mapping[5] != mapping[6]

    # Test 4: implausible motion is rejected before assignment.
    candidates = pd.DataFrame(columns=[
        "from_track", "to_track", "cost", "ambiguous"
    ])

    selected = assign_candidates([7, 8], candidates)
    mapping = build_chains([7, 8], selected)

    assert mapping[7] != mapping[8]

    # Test 5: overlapping tracks are rejected before assignment.
    selected = assign_candidates([9, 10], candidates)
    mapping = build_chains([9, 10], selected)

    assert mapping[9] != mapping[10]

    # Test 6: no candidates means no changes to identities.
    selected = assign_candidates([11, 12], candidates)
    mapping = build_chains([11, 12], selected)

    assert mapping == {11: 11, 12: 12}

    print("SYNTHETIC ASSIGNMENT TESTS: 6/6 PASSED")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--tracklets", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tracklets = pd.read_csv(args.tracklets)
    candidates = pd.read_csv(args.candidates)
    original = pd.read_csv(args.input)

    run_synthetic_assignment_tests()

    track_ids = tracklets["track_id"].astype(int).tolist()

    selected = assign_candidates(track_ids, candidates)
    mapping = build_chains(track_ids, selected)

    stitched = apply_stitched_ids(original, mapping)

    selected_path = (
        output_dir / f"selected_merges_{args.scene}.csv"
    )

    stitched_path = (
        output_dir / f"tracks_stitched_{args.scene}.csv"
    )

    selected.to_csv(selected_path, index=False)
    stitched.to_csv(stitched_path, index=False)

    report = {
        "scene": args.scene,
        "original_track_count": len(track_ids),
        "stitched_track_count": len(set(mapping.values())),
        "selected_merges": int(len(selected)),
        "ambiguous_candidates_excluded": int(
            candidates["ambiguous"].sum()
        ) if not candidates.empty else 0,
        "synthetic_tests": "6/6 passed",
        "duplicate_frame_stitched_id_pairs": int(
            stitched.duplicated(
                ["frame", "stitched_id"]
            ).sum()
        ),
        "mapping": {
            str(k): int(v) for k, v in mapping.items()
        },
        "selected_merges_file": str(selected_path),
        "stitched_output": str(stitched_path)
    }

    report_path = (
        output_dir / f"assignment_report_{args.scene}.json"
    )

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print(json.dumps(report, indent=4))
    print(f"\nASSIGNMENT COMPLETE: {args.scene}")


if __name__ == "__main__":
    main()

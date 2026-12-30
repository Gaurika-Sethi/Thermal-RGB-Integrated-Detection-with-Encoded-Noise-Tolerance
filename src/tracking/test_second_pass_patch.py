import sys
from pathlib import Path

import torch

VENDOR_ROOT = Path(__file__).resolve().parent / "vendor"
sys.path.insert(0, str(VENDOR_ROOT))

from bytetracker_patched import BYTETracker


def make_detections(rows):
    return torch.tensor(rows, dtype=torch.float32)


def main():
    tracker = BYTETracker(
        track_thresh=0.45,
        track_buffer=25,
        match_thresh=0.80,
        frame_rate=25,
    )

    # Frame 1: create one confirmed track.
    frame_1 = make_detections([
        [100, 100, 150, 200, 0.90, 0],
    ])

    output_1 = tracker.update(frame_1, None)

    assert len(output_1) == 1, (
        f"Expected one confirmed track, got {len(output_1)}"
    )

    print("Frame 1: one confirmed track created.")

    # Frame 2: one high-score and three low-score detections.
    frame_2 = make_detections([
        [100, 100, 150, 200, 0.90, 0],
        [200, 100, 250, 200, 0.20, 0],
        [300, 100, 350, 200, 0.25, 0],
        [400, 100, 450, 200, 0.30, 0],
    ])

    output_2 = tracker.update(frame_2, None)

    print("\nSECOND-PASS SYNTHETIC TEST")
    print("-------------------------")
    print("Low-score detections: 3")
    print(
        "Mismatch frames:",
        tracker.second_pass_mismatch_frames,
    )
    print(
        "Detections dropped:",
        tracker.second_pass_dropped_detections,
    )
    print(
        "Maximum mismatch:",
        tracker.second_pass_max_mismatch,
    )
    print("Output tracks:", len(output_2))


if __name__ == "__main__":
    main()
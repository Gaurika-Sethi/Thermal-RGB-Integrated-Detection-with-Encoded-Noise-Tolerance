from pathlib import Path
import pandas as pd

checks = [
    (
        "DARK",
        Path("outputs/tracked_detections_llvip_dark_B0.csv"),
        Path("outputs/patching/dark_patched.csv"),
    ),
    (
        "LIGHT",
        Path("outputs/tracked_detections_llvip_light_B0.csv"),
        Path("outputs/patching/light_patched.csv"),
    ),
]

for name, baseline_path, patched_path in checks:
    print(f"\n{name} PATCHED vs B0")

    baseline = pd.read_csv(baseline_path)
    patched = pd.read_csv(patched_path)

    print("B0 shape:", baseline.shape)
    print("Patched shape:", patched.shape)

    try:
        pd.testing.assert_frame_equal(
            baseline,
            patched,
            check_exact=True,
            check_dtype=False,
        )
        print("RESULT: EXACT MATCH")
    except AssertionError as error:
        print("RESULT: OUTPUT CHANGED")
        print(error)
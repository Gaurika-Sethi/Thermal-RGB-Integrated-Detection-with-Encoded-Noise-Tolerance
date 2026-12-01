# IRIS --- Integrated RGB--Infrared Intelligence System

**Reliability-aware multimodal fusion and multi-person tracking under
varying illumination**

IRIS combines visible-spectrum RGB detections with infrared (IR)
detections, aligns the modalities spatially, estimates their reliability
over time, fuses detections adaptively, and tracks people across video
frames.

> **Scope clarification:** The current implementation includes RGB--IR
> person detection, homography-based alignment, reliability-aware
> adaptive fusion, ByteTrack-based multi-person tracking, and
> prediction-residual diagnostics. **Anomaly detection is a planned
> extension, not an implemented feature.

## Contents

-   [Overview](#overview)
-   [Pipeline](#pipeline)
-   [Methodology](#methodology)
-   [Experimental Results](#experimental-results)
-   [Repository Structure](#repository-structure)
-   [Installation](#installation)
-   [Execution Order](#execution-order)
-   [Configuration](#configuration)
-   [Limitations](#limitations)
-   [Future Work](#future-work)

## Overview

Visible-spectrum cameras can provide strong person detections in
well-lit scenes, but their performance may deteriorate in low
illumination. Infrared sensing provides complementary information. IRIS
combines both modalities and adapts their contribution according to
observed detection reliability instead of relying on a fixed day/night
switch.

The current pipeline consists of: 1. YOLOv8 person detection on RGB
frames. 2. YOLO-based person detection on IR frames. 3. Homography-based
alignment of IR detections to RGB coordinates. 4. Rolling reliability
estimation for each modality. 5. Reliability-aware matching and adaptive
fusion. 6. ByteTrack multi-person tracking on fused detections. 7.
Track-lifecycle inspection and prediction-residual diagnostics.

Experiments use paired RGB and IR data from LLVIP under different
illumination conditions.

## Pipeline

``` text
RGB video -> YOLOv8 RGB detector -> RGB detections ----+
                                                       |
                                                       v
                                                Reliability-aware
                                                matching and fusion
                                                       |
IR video -> trained IR YOLO -> IR detections           |
                         -> Homography alignment ------+
                                                       |
                                                       v
                                               Fused detections
                                                       |
                                                       v
                                                    ByteTrack
                                                       |
                                                       v
                                            Track IDs / trajectories
                                                       |
                                                       v
                                         Diagnostics and evaluation
```

## Methodology

### RGB detection

The RGB branch runs YOLOv8 person detection on visible-spectrum frames.
Detection records contain frame indices, bounding boxes, and confidence
scores.

### IR detection

The inspected `src/IR_detection/detector.py` loads an Ultralytics YOLO
model from `models/thermal/best.pt`, filters for the person class, and
uses a confidence threshold of `0.25`. Its CSV output contains frame,
box centre, box width and height, and confidence. The repository also
contains `models/thermal/best.onnx`.

### Homography-based alignment

RGB and IR cameras have different coordinate systems and may exhibit
lateral displacement. A homography maps IR image coordinates into the
RGB coordinate system so detections can be compared.

ORB feature matching with RANSAC was evaluated for the dark LLVIP pair
but rejected because matches concentrated around a bright lamp and the
resulting alignment was visually unacceptable. Manual point
correspondences were used for the dark-scene calibration.

For the dark calibration, six manually selected correspondences produced
a median reprojection error of approximately **4.74 px** and a maximum
of approximately **9.61 px** on the calibration points. These are
calibration-point errors, not an independent measure of global alignment
accuracy. Visual checks were also performed on sampled frames.

### Rolling reliability estimation

For modality (m) at frame (t), detection rate is calculated over a
rolling window:

\[
d_m(t)=`\frac{\text{frames with at least one valid detection in }[t-W,t]}{W}`{=tex}
\]

Mean confidence (c_m(t)) is calculated over valid detections in the
window and is zero when there are no valid detections.

The reliability score is:

\[ R_m(t)=d_m(t)^`\alpha `{=tex}c_m(t)^`\beta`{=tex} \]

Selected experimental parameters:

-   Window size: (W=30)
-   Detection-rate exponent: (`\alpha=1.0`{=tex})
-   Confidence exponent: (`\beta=0.75`{=tex})

These values were selected through parameter search on the available
test scenes; they are not claimed to be globally optimal.

### Reliability-aware adaptive fusion

After alignment, RGB and IR detections are matched per frame using
greedy nearest-centroid one-to-one matching. The matching threshold is
**50 pixels**; candidates at or above this distance are rejected.

For a matched pair:

\[ w\_{RGB}=R\_{RGB}C\_{RGB}, `\qquad`{=tex} w\_{IR}=R\_{IR}C\_{IR} \]

The fused centre is:

\[ p_f=`\frac{w_{RGB}p_{RGB}+w_{IR}p_{IR}}{w_{RGB}+w_{IR}}`{=tex} \]

The implemented fused confidence is:

\[ C_f=`\frac{w_{RGB}+w_{IR}}{R_{RGB}+R_{IR}}`{=tex} \]

with an arithmetic-mean fallback if the total matched weight is zero.

Unmatched detections receive a penalty:

\[ S_m=R_m C_m `\times 0.7`{=tex} \]

They are retained only when the penalized score exceeds the configured
threshold. Unmatched thresholds are scene- and modality-specific in the
experiments. Fused detections are represented in RGB coordinates and
clipped to the RGB frame dimensions.

### ByteTrack multi-person tracking

ByteTrack is applied once to the fused detections. The documented LLVIP
baseline configuration is:

  Parameter           Value
  ---------------- --------
  `track_thresh`       0.45
  `track_buffer`         25
  `match_thresh`       0.80
  Frame rate         25 FPS

The tracking utilities prepare fused detections, assign track IDs,
visualize trajectories, and inspect track lifecycle and gaps.

Prediction-residual logging is included as a diagnostic. A
coordinate-convention bug was identified in the logger and corrected by
using the track's `tlwh` position for the predicted-centre comparison.
The project author confirmed that this correction is complete. Residuals
are diagnostics, not a substitute for ground-truth tracking metrics.

## Experimental Results

### Mean reliability

  Scene     RGB mean reliability   IR mean reliability
  ------- ---------------------- ---------------------
  Light                 0.466817              0.177998
  Dark                  0.015244              0.418722

The tested scenes show the intended qualitative behaviour: RGB
contributes more strongly in the light scene, while IR contributes more
strongly in the dark scene. This does not establish universal
optimality.

### Adaptive-fusion output counts

  Scene     Total output rows   Matched   RGB-only   IR-only
  ------- ------------------- --------- ---------- ---------
  Light                19,985     2,845     16,333       807
  Dark                    882       109          2       771

These are output counts, not precision, recall, or detection-accuracy
measurements.

A sampled weight analysis reported approximately **62.83% RGB / 37.17%
IR** contribution in the light scene and **14.78% RGB / 85.22% IR** in
the dark scene. The strict target of less than 10% RGB contribution in
the dark scene was not met, although IR contribution was dominant.

### ByteTrack baseline

  Metric                                  Light    Dark
  ------------------------------------ -------- -------
  Fused input rows                       19,985     882
  Tracked rows                           14,647     844
  Unique track IDs                          288       8
  Short tracks (\<5 observed frames)         58       2
  Tracks with gaps                          186       7
  Internal missing frames                 2,458     119
  Mean observed track length              50.86   105.5

Tracked-row retention is not tracking accuracy. The experiments do not
establish ground-truth identity-switch rates or benchmark-level IDF1,
HOTA, or MOTA. Visual inspection identified fragmentation in a
dark-scene example where a person repeatedly disappeared behind trees;
this was treated as fragmentation, not conclusively as an identity
switch.

### Validation notes

-   Homography was visually checked on sampled frames for the documented
    scene pairs.
-   Fusion output structure, numeric validity, coordinate bounds, and
    labels were audited.
-   ByteTrack input preparation and tracked-box structure were audited.
-   A short track is defined as a track with fewer than five unique
    observed frames. Such tracks are counted and investigated; their
    presence is not automatically a software failure.
-   The exact Dark-13 and Dark-15 clips in an earlier plan were
    unavailable for one parameter-validation step; available light and
    dark recordings were substituted. This limits claims about those
    exact planned clips.

## Repository Structure

This is a simplified view of tracked files. Generated frames,
intermediate outputs, and local data are omitted.

``` text
IRIS/
├── docs/
│   ├── ADAPTIVE_THERMAL_RGB_FUSION_DAYS_09_15.md
│   ├── BYTETRACK_VALIDATION_REPORT_CORRECTION.md
│   ├── BYTETRACK_VALIDATION_REPORT_CORRECTION_UPDATED.md
│   ├── PHASE_4_TASK_2_PREDICTION_RESIDUAL_LOGGING.md
│   ├── bytetrack_tuning.md
│   ├── homography_calibration_notes.md
│   └── thermal_rgb_day17_day22_notes.md
├── models/
│   ├── rgb/yolov8n.pt
│   └── thermal/
│       ├── best.pt
│       └── best.onnx
├── notebooks/
│   ├── day2_flir_to_yolo.ipynb
│   ├── day_5_training.ipynb
│   ├── day_6_thermal_result_analysis.ipynb
│   ├── day_9_export_to_ONNX.ipynb
│   └── rgb_detection_colab.ipynb
├── src/
│   ├── IR_detection/
│   ├── fusion/
│   ├── rgb_detection/
│   ├── tracking/
│   ├── utils/
│   └── visualization/
└── requirements.txt
```

## Installation

### Prerequisites

-   Python environment compatible with the installed PyTorch and
    Ultralytics versions
-   Supported CPU or CUDA-enabled GPU
-   RGB and IR video/frame inputs
-   Model weights and scene-specific homography calibration files

### Environment setup

``` powershell
git clone <your-repository-url>
cd <repository-directory>

python -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

For Linux/macOS, activate the environment with:

``` bash
source .venv/bin/activate
```

The supplied requirements include PyTorch, Torchvision, Ultralytics,
OpenCV, Pillow, NumPy, Pandas, Matplotlib, ONNX, ONNX Runtime, PyYAML,
and tqdm. For GPU execution, install a PyTorch build compatible with the
machine's CUDA environment.

## Execution Order

Run the pipeline in dependency order:

1.  Run the RGB detector and generate frame-indexed RGB detections.
2.  Run the IR detector and generate frame-indexed IR detections.
3.  Select and validate the homography for the corresponding RGB--IR
    scene pair.
4.  Warp IR bounding boxes into RGB coordinates.
5.  Calculate rolling reliability and run adaptive fusion.
6.  Prepare fused detections in ByteTrack's expected input format.
7.  Run ByteTrack on the fused detection stream.
8.  Audit fusion and tracking outputs; inspect annotated videos, track
    lifecycle, and residual diagnostics.

Example script entry points (run from the repository root):

``` powershell
python src/IR_detection/run_detector.py
python src/fusion/alpha_beta_search.py
python src/fusion/audit_fusion.py
python src/tracking/prepare_bytetrack_input.py
python src/tracking/run_bytetrack.py
```

These commands illustrate repository entry points, not a guarantee that
every script accepts arbitrary command-line paths. Check each script's
configuration section and update local paths and scene-specific
settings. The inspected IR detector contains hard-coded local paths that
must be changed on another machine.

## Configuration

  Setting                                 Value / behaviour
  --------------------------------------- ----------------------------
  Reliability window (W)                  30 frames
  Reliability exponent (`\alpha`{=tex})   1.0
  Confidence exponent (`\beta`{=tex})     0.75
  IR-to-RGB matching threshold            50 px
  Unmatched-detection penalty             0.7
  ByteTrack `track_thresh`                0.45
  ByteTrack `track_buffer`                25
  ByteTrack `match_thresh`                0.80
  ByteTrack frame rate                    25 FPS
  IR detector confidence threshold        0.25 in inspected detector

Some unmatched-detection thresholds vary by scene and modality. Use the
homography matrix corresponding to the camera pair; do not reuse a
calibration matrix for another scene without validation.

## Limitations

-   **Scene-specific calibration:** homography quality depends on the
    camera pair and scene. Approximate planar alignment does not
    guarantee perfect alignment for all objects or depths.
-   **Scene-specific tuning:** reliability exponents and unmatched
    thresholds were tuned on a limited set of test scenes.
-   **Dark-scene RGB contribution:** IR dominates in the tested dark
    scene, but the stricter target of less than 10% RGB contribution was
    not met in the sampled weight analysis.
-   **Track fragmentation:** repeated occlusion or disappearance can
    split one person's trajectory across multiple IDs. The current
    pipeline does not include a dedicated ReID module.
-   **No ground-truth tracking benchmark:** reported counts and visual
    inspection do not establish identity accuracy or benchmark-level
    tracking performance.
-   **No anomaly detector yet:** anomaly detection is planned, not
    implemented.
-   **Deployment not integrated:** companion-computer, drone, and
    MAVLink deployment remain possible future directions.

## Future Work

1.  **Anomaly detection:** define the anomalies or events of interest,
    implement a detection module, and validate it against labelled
    examples.
2.  **Broader evaluation:** report detection precision/recall and
    suitable ground-truth tracking metrics on a defined benchmark.
3.  **Deployment:** investigate companion-computer implementation and
    drone/MAVLink integration after software validation.

## Acknowledgements

This project uses the LLVIP visible--infrared dataset for multimodal
person-detection experiments and the Ultralytics YOLO and ByteTrack
ecosystem for detection and tracking components. Consult the
corresponding dataset and software licences before redistribution.

------------------------------------------------------------------------

**Project status:** RGB--IR detection, homography-based alignment,
reliability-aware adaptive fusion, ByteTrack integration, and the
residual-logging correction are implemented. Anomaly detection and
deployment extensions remain planned work.

# Thermal--RGB Integrated Detection: Offline Tracklet Stitching Record

**Project:** Thermal--RGB Integrated Detection with Encoded Noise
Tolerance\
**Process:** Offline tracklet stitching after ByteTrack (B0)\
**Scenes:** Dark and Light\
**Record status:** Completed through manual visual audit\
**Frame rate used:** 25 FPS\
**Date of record:** 25 December 2026

------------------------------------------------------------------------

## 1. Purpose

This process attempts to reconnect fragmented person tracks produced by
the existing detection, fusion, and ByteTrack pipeline. ByteTrack
assigns temporary track IDs while detections remain sufficiently
continuous. When a person is missed, occluded, or temporarily lost, a
later detection of the same person may receive a new ID.

The stitching stage operates offline on the existing tracked detection
CSVs. It identifies plausible links between the end of one tracklet and
the beginning of another, assigns links globally, and adds a persistent
`stitched_id` without changing the original detection rows.

The objective was to reduce fragmentation while avoiding incorrect
identity associations. The process was applied separately to the Dark
and Light sequences.

**Scope boundary:** This is a post-tracking identity-association stage.
It does not rerun the detector, fusion, or ByteTrack, and it does not
alter the original B0 results.

## 2. Inputs and preservation

### 2.1 Main inputs

The process used the B0 tracked detections for the two scenes, together
with the corresponding ByteTrack input audit CSVs. The audit inputs
supplied the `source`/fusion-origin information needed to associate each
tracked detection with its fusion type.

The tracked input schema used by the stitching preparation stage was:

-   `frame`
-   `x1`, `y1`, `x2`, `y2`
-   `track_id`
-   `class_id`
-   `confidence`

The preparation stage added `fusion_type` while retaining the original
detection and track information.

### 2.2 Video inputs for visual review

The visual review used the RGB videos because the fused detections and
thermal detections had already been represented in RGB image
coordinates:

-   `data/raw/RGB_dark_vid.mp4`
-   `data/raw/RGB_light_vid.mp4`

The IR videos were not used as the reference for these contact sheets.

### 2.3 Preservation rule

Original B0 tracked CSVs and upstream fusion/ByteTrack outputs were
treated as immutable baselines. Stitching outputs were written
separately. The process adds a new identity field; it does not rewrite
the original `track_id`.

------------------------------------------------------------------------

## 3. Pipeline overview

The stitching workflow had six phases:

1.  Prepare stitching inputs and recover fusion type.
2.  Extract tracklet-level temporal, geometric, and motion information.
3.  Generate candidate links using temporal, motion, and size gates.
4.  Select links using global assignment and construct stitched identity
    chains.
5.  Test the production candidate-generation logic using synthetic
    cases.
6.  Visually review every selected merge in the Dark and Light scenes.

The data flow is:

``` text
B0 tracked detections + ByteTrack input audit CSVs
                     |
                     v
       Phase 1: prepare stitching inputs
       (match tracked boxes; recover fusion_type)
                     |
                     v
       Phase 2: extract tracklet descriptors
       (duration, endpoints, height, velocity)
                     |
                     v
       Phase 3: generate candidate links
       (gap + motion gate + size gate + ambiguity)
                     |
                     v
       Phase 4: global assignment and chain IDs
       (Hungarian assignment; stitched_id)
                     |
                     v
       Phase 5: synthetic production-logic tests
                     |
                     v
       Phase 6: visual audit of selected merges
                     |
                     v
       Final stitched CSVs + audit records
```

Dark and Light were processed independently. No identity link was
created across the two sequences.

## 4. Phase 1 --- stitching input preparation

### 4.1 Objective

The B0 tracked detection files did not directly contain the
fusion-origin label required by the stitching logic. The preparation
script matched each tracked detection to its corresponding ByteTrack
input detection and recovered `fusion_type`.

The matching was performed within the same frame and class, using box
overlap and a confidence-equality constraint. Confidence equality used a
tolerance of `1e-5`. This constraint was important because an
unconstrained IoU assignment initially produced confidence mismatches in
the Light scene.

### 4.2 Script and outputs

Script:

-   `src/tracking/stitching/prepare_stitching_inputs.py`

Canonical outputs:

-   `outputs/stitching/tracked_dark_stitch_input.csv`
-   `outputs/stitching/tracked_light_stitch_input.csv`
-   `outputs/stitching/udit_report.json`

### 4.3 Final validation

  Metric                                    Dark    Light
  ------------------------------------- -------- --------
  Input tracked rows                         844   14,647
  Matched rows                               844   14,647
  Unmatched rows                               0        0
  Duplicate `(frame, track_id)` pairs          0        0
  Missing `fusion_type`                        0        0
  Invalid boxes                                0        0
  Confidence mismatches above `1e-5`           0        0
  Minimum matched IoU                     0.5410   0.4869
  Median matched IoU                      0.9573   0.9183

Fusion-origin distribution recovered:

  Fusion type        Dark    Light
  ---------------- ------ --------
  `thermal_only`      742      354
  `both`              100    2,048
  `rgb_only`            2   12,245

**Phase 1 result:** Passed. Every tracked row was matched and assigned a
fusion type, with no duplicate frame-track pairs or invalid boxes.

## 5. Phase 2 --- tracklet extraction

### 5.1 Objective

Each original ByteTrack ID was summarized as a tracklet. A tracklet
represents the observed portion of one temporary track ID and provides
the information needed to evaluate whether it can connect to another
tracklet.

The script was:

-   `src/tracking/stitching/extract_tracklets.py`

It uses the production function `extract_tracklets()`.

### 5.2 Tracklet descriptors

For every `track_id`, the script calculated:

-   First and last observed frame.
-   Number of observed detections.
-   Temporal span and internal missing-frame count.
-   Duration in seconds.
-   Median bounding-box height.
-   Start and end bounding-box centre coordinates.
-   Start and end velocity from least-squares linear regression.
-   Start and end speed in body-heights per second.
-   Start and end fusion type.
-   Endpoint eligibility and status.

The velocity fit used the first and last `K` observations, where:

\[ K = `\min`{=tex}(10,; `\text{number of observations}`{=tex}) \]

The independent variable was time in seconds, calculated using 25 FPS.
Velocity was estimated by fitting a straight line to the observed
box-centre coordinates.

### 5.3 Velocity cap and eligibility

Velocity estimates above 4 body-heights per second were capped to 4
body-heights per second. Raw speed and cap flags were retained in the
tracklet outputs.

A tracklet was eligible for endpoint matching only if it had at least
five observations. Short tracklets were retained in the data but
excluded from candidate matching.

### 5.4 Outputs

-   `outputs/stitching/tracklets_dark.csv`
-   `outputs/stitching/tracklets_light.csv`
-   `outputs/stitching/tracklet_report_dark.json`
-   `outputs/stitching/tracklet_report_light.json`

### 5.5 Final validation

  Metric                                           Dark    Light
  --------------------------------------------- ------- --------
  Total tracklets                                     8      288
  Eligible tracklets (`observed >= 5`)                6      230
  Short/ineligible tracklets                          2       58
  Total observations                                844   14,647
  Maximum capped start speed (body-heights/s)     0.809      4.0
  Maximum capped end speed (body-heights/s)       0.809      4.0

In the Light scene, three start-velocity estimates and three
end-velocity estimates were capped. The maximum raw Light speed was
approximately 7.834 body-heights per second. No Dark velocity estimate
required capping.

**Phase 2 result:** Passed. Tracklet extraction produced finite
descriptors, respected the eligibility rule, and applied the velocity
cap consistently.

## 6. Phase 3 --- candidate link generation

### 6.1 Objective

The candidate generator evaluates whether the end of tracklet A could
plausibly connect to the beginning of tracklet B. It does not make the
final assignment; it creates a set of possible directed links and marks
ambiguous links.

Script:

-   `src/tracking/stitching/generate_stitch_candidates.py`

Production function:

-   `generate_candidates(tracklets, cfg)`

### 6.2 Configuration

The final configuration was:

  ------------------------------------------------------------------------
  Parameter                                    Value Meaning
  --------------------- ---------------------------- ---------------------
  FPS                                             25 Video frame rate

  Maximum gap                                  3.0 s Maximum allowed time
                                                     between A's last
                                                     frame and B's first
                                                     frame

  (`\sigma`{=tex}\_0)                            0.3 Base motion
                                                     uncertainty

  (`\sigma`{=tex}\_v)                            0.4 Motion uncertainty
                                                     growth with gap

  Motion chi-square                             9.21 Motion gate
  threshold                                          

  Base log-size                                  0.5 Maximum allowed
  tolerance                                          absolute log height
                                                     ratio

  Size cost scale                               0.25 Scale used in size
                                                     cost

  Fusion-change                                  2.0 Doubles size
  tolerance multiplier                               tolerance when
                                                     endpoint fusion types
                                                     differ

  Ambiguity cost margin                          2.0 Margin for
                                                     identifying close
                                                     alternatives

  Minimum observations                             5 Minimum tracklet
                                                     observations for
                                                     eligibility
  ------------------------------------------------------------------------

### 6.3 Temporal gate

For a directed candidate A → B, the frame gap was:

\[ g = `\text{first\_frame}`{=tex}\_B - `\text{last\_frame}`{=tex}\_A \]

A candidate was considered only if:

\[ 1 `\leq `{=tex}g `\leq `{=tex}G\_{`\max`{=tex}} \]

where (G\_{`\max`{=tex}}) corresponds to three seconds at 25 FPS, or 75
frames. This also prevents temporal overlap from being treated as a
valid transition.

### 6.4 Motion prediction and gate

The end position of A was extrapolated using its end velocity:

\[ `\hat{x}`{=tex}*B = x*{A,`\text{end}`{=tex}} +
v\_{x,A,`\text{end}`{=tex}},t \]

\[ `\hat{y}`{=tex}*B = y*{A,`\text{end}`{=tex}} +
v\_{y,A,`\text{end}`{=tex}},t \]

where (t=g/25) seconds.

The displacement between the predicted endpoint and B's start centre was
normalized by A's median box height:

\[ d = `\frac{\text{distance in pixels}}{h_A}`{=tex} \]

Motion variance was:

\[ `\sigma`{=tex}\^2 = `\sigma`{=tex}\_0\^2 + (`\sigma`{=tex}\_v t)\^2
\]

The motion score was:

\[ S\_{`\text{motion}`{=tex}} = `\frac{d^2}{\sigma^2}`{=tex} \]

A candidate was rejected when:

\[ S\_{`\text{motion}`{=tex}} \> 9.21 \]

### 6.5 Size consistency gate and cost

The height ratio was:

\[ `\rho `{=tex}= `\frac{h_B}{h_A}`{=tex} \]

The size difference was represented by:

\[ \|`\ln`{=tex}(`\rho`{=tex})\| \]

The base tolerance was 0.5. If the fusion type at A's end differed from
the fusion type at B's start, the tolerance was doubled to 1.0.
Importantly, the size cost scale remained 0.25; only the admissible size
tolerance was multiplied.

The size score was:

\[ S\_{`\text{size}`{=tex}} =
`\left`{=tex}(`\frac{\ln(\rho)}{0.25}`{=tex}`\right`{=tex})\^2 \]

The total candidate cost was:

\[ C = S\_{`\text{motion}`{=tex}} + S\_{`\text{size}`{=tex}} \]

Lower cost indicates a more favourable geometric/motion match, but cost
alone does not prove that two tracklets belong to the same person.

### 6.6 Ambiguity handling

The generator examined alternatives for both endpoints:

-   Other possible successors from the same A.
-   Other possible predecessors into the same B.

A candidate was marked ambiguous if a second-best alternative was within
2.0 cost units of the best candidate on either side. Ambiguous
candidates were excluded from the final assignment.

This conservative rule is particularly relevant in crowded scenes, where
several people may be spatially close.

### 6.7 Phase 3 results

  Metric                                        Dark   Light
  ------------------------------------------- ------ -------
  Total tracklets                                  8     288
  Eligible tracklets                               6     230
  Candidate pairs                                  3     120
  Ambiguous candidates                             0      61
  Unambiguous candidates                           3      59
  Unique source tracks with candidates             3      78
  Unique destination tracks with candidates        3      84

The Dark candidate links formed the possible sequence:

-   1 → 2
-   2 → 5
-   5 → 6

**Phase 3 result:** Passed the configured temporal, motion, size, and
ambiguity checks.

## 7. Phase 4 --- global assignment and stitched identities

### 7.1 Objective

Candidate generation can produce multiple possible links involving the
same tracklet. The assignment stage chooses a globally consistent set of
links.

Script:

-   `src/tracking/stitching/assign_stitched_tracks.py`

### 7.2 Global assignment

The script uses the Hungarian algorithm
(`scipy.optimize.linear_sum_assignment`) on an augmented assignment
matrix.

The assignment enforces:

-   At most one successor for each track.
-   At most one predecessor for each track.
-   Ambiguous candidates are excluded.
-   Invalid or non-finite costs are rejected.
-   Dummy unmatched choices allow a track to remain unlinked.

The assignment matrix uses a large reward for feasible edges so that the
solver prioritizes the number of feasible links and then minimizes their
costs.

### 7.3 Chain construction

Selected directed links are converted into chains. Each chain receives
the original ID of its root track as its `stitched_id`.

For example, the Dark links:

``` text
1 -> 2 -> 5 -> 6
```

produce the mapping:

``` text
Original track IDs: 1, 2, 5, 6
Stitched ID:        1
```

Unlinked tracks retain their own IDs as stitched IDs.

The implementation checks for self-links, multiple successors, multiple
predecessors, cycles, repeated assignments, and tracks left outside all
chains.

### 7.4 Output preservation

The `apply_stitched_ids()` function copies the original detection
DataFrame and adds a `stitched_id` column by mapping the original
`track_id`. It does not fabricate detections or remove rows.

It checks that:

-   No stitched ID is missing.
-   No duplicate `(frame, stitched_id)` pair exists.

### 7.5 Phase 4 results

  Metric                                     Dark   Light
  ---------------------------------------- ------ -------
  Original track count                          8     288
  Selected merges                               3      40
  Final stitched IDs                            5     248
  Ambiguous candidates excluded                 0      61
  Duplicate `(frame, stitched_id)` pairs        0       0
  Assignment/chain synthetic tests            6/6     6/6

Dark mapping:

    Original track ID   Stitched ID
  ------------------- -------------
                    1             1
                    2             1
                    5             1
                    6             1
                    3             3
                    4             4
                    7             7
                    8             8

The Light assignment selected 40 links from the candidate set. The
resulting 248 stitched identities comprise 218 singleton chains, 22
chains containing two original IDs, seven chains containing three
original IDs, and one chain containing five original IDs.

### 7.6 Outputs

-   `outputs/stitching/selected_merges_dark.csv`
-   `outputs/stitching/selected_merges_light.csv`
-   `outputs/stitching/tracks_stitched_dark.csv`
-   `outputs/stitching/tracks_stitched_light.csv`
-   `outputs/stitching/assignment_report_dark.json`
-   `outputs/stitching/assignment_report_light.json`

**Phase 4 result:** Passed structural assignment and output-integrity
checks.

## 8. Phase 5 --- end-to-end synthetic gate tests

The synthetic tests called the actual production functions from
`extract_tracklets.py` and `generate_stitch_candidates.py`. They did not
merely recreate the intended logic in a separate test implementation.

Test script:

-   `src/tracking/stitching/test_stitching_gates.py`

The six scenarios and results were:

  -----------------------------------------------------------------------
  Test scenario           Expected behaviour      Result
  ----------------------- ----------------------- -----------------------
  Straight walker,        Candidate should merge  PASS
  40-frame difference                             

  Stationary loiterer     Candidate should merge  PASS

  Crossing-person         Ambiguous alternatives  PASS
  ambiguity               should be rejected      

  Implausible transition  Motion gate should      PASS
                          reject                  

  Overlapping tracks      Temporal gate should    PASS
                          reject                  

  (G\_{`\max`{=tex}}=0)   No positive-gap         PASS
                          candidate should be     
                          generated               
  -----------------------------------------------------------------------

Terminal result:

``` text
[PASS] Straight walker, 40-frame difference
[PASS] Stationary loiterer
[PASS] Crossing-person ambiguity
[PASS] Implausible transition
[PASS] Overlapping tracks
[PASS] G_max = 0

RESULT: 6/6 tests passed
```

**Interpretation:** These tests validate the tested synthetic
candidate-generation behaviours. They do not establish real-world
identity accuracy or prove that every real merge is correct.

## 9. Phase 6 --- manual visual audit

### 9.1 Method

Every selected merge was reviewed using RGB video contact sheets. For
each proposed A → B link, the contact sheet showed:

-   The last three observed frames of track A.
-   The first three observed frames of track B.
-   The bounding box for the relevant track.
-   Track ID and frame number.
-   The candidate link and its cost.

The contact sheets were generated from the corresponding RGB videos
because the detections were in RGB coordinates.

The review CSVs used the `notes` column to record the user's final
`y`/`n` observations. The `verdict` column remained blank due to a
column-placement difference. For the final audit, the `notes` entries
are treated as the user's verdicts.

Verdict interpretation:

-   `y`: accepted as the same person.
-   `n`: rejected as different people.
-   `u`: uncertain.

No uncertain entries were present in the final uploaded review sheets.

### 9.2 Dark scene audit

The selected Dark merges were:

    From track   To track       Cost Final observation
  ------------ ---------- ---------- -------------------
             1          2   0.583646 Y
             2          5   0.081217 Y
             5          6   0.349645 Y

Results:

-   Selected merges reviewed: 3
-   Accepted: 3
-   Rejected: 0
-   Uncertain: 0

\[ `\text{Observed merge precision}`{=tex} =
`\frac{3}{3}`{=tex}`\times100`{=tex} = 100% \]

The accepted links form the chain:

``` text
1 -> 2 -> 5 -> 6
```

This is the manually reviewed precision among the selected Dark merges,
not a measure of overall detector or tracker accuracy.

### 9.3 Light scene audit

The Light review contained 40 selected merges.

Results:

-   Selected merges reviewed: 40
-   Accepted: 17
-   Rejected: 23
-   Uncertain: 0

\[ `\text{Observed merge precision}`{=tex} =
`\frac{17}{40}`{=tex}`\times100`{=tex} = 42.5% \]

The 23 rejected links are retained in the audit as observed stitching
errors. The user elected not to revisit or correct these detections and
links.

### 9.4 Consolidated results

  Metric                                             Dark       Light
  -------------------------------------------- ---------- -----------
  Original tracklets                                    8         288
  Selected merges                                       3          40
  Accepted merges                                       3          17
  Rejected merges                                       0          23
  Uncertain merges                                      0           0
  Manually reviewed merge precision              **100%**   **42.5%**
  Final stitched IDs before manual rejection            5         248

**Important interpretation:** The selected merge counts and stitched-ID
counts describe the generated stitching outputs before manual review.
The manual audit identifies which selected links were accepted or
rejected. Unless a separate corrected stitched CSV is generated, the
original `tracks_stitched_*.csv` files still contain all selected links,
including links later marked `n` in the review sheet.

## 10. Limitations and observed explanation of Light-scene errors

The Light RGB sequence is substantially more crowded than the Dark
sequence. The user's visual observations identified frequent overlaps
and close interactions between people.

In particular:

-   One person may leave the frame while another enters within
    approximately 0.5--1 second.
-   A new person may enter or stand very close to the position occupied
    by the previous person.
-   Multiple people may overlap or pass close to one another.
-   Under these conditions, detections and temporary ByteTrack IDs can
    become difficult to associate consistently.
-   A later tracklet can therefore be geometrically plausible as a
    continuation while actually belonging to a different person.

These crowded-scene conditions are the user's observed explanation for
the weaker Light-scene result. They are plausible contributors, but the
audit does not establish them as independently proven causes for every
rejected link.

Limited GPU availability also constrained the computational resources
available for high-grade detection and tracking experiments. The quality
of upstream detection, fusion, and ByteTrack outputs may consequently
have influenced the stitching stage. This is recorded as a project
limitation, not as a measured causal attribution.

### 10.1 No post-audit correction

The user explicitly decided not to revisit or correct the detections,
fusion outputs, ByteTrack IDs, or stitching links after the manual
review. The 23 rejected Light merges remain documented as failures of
the current pipeline.

The final record therefore reports the measured manual-review results
honestly rather than presenting the Light result as successfully
corrected.

## 11. Final interpretation

The stitching pipeline was implemented and passed its structural checks
and six synthetic candidate-generation tests.

The manual visual audit showed a substantial difference between the two
scenes:

-   **Dark:** 3 of 3 selected merges accepted, giving 100% observed
    merge precision.
-   **Light:** 17 of 40 selected merges accepted, giving 42.5% observed
    merge precision.

The results suggest that the proposed motion- and size-based offline
stitching approach can reconnect fragmented tracklets in the reviewed
Dark scene. Its performance is less reliable in the crowded Light scene,
where close interactions and rapid person transitions make identity
association more difficult.

These results should be presented as scene-specific manual-review
outcomes. They should not be generalized as overall tracking accuracy,
detector accuracy, or a benchmark result.

## 12. File inventory and retention guidance

The following is the recommended record set. Paths are relative to the
project root unless otherwise stated.

### 12.1 Keep --- final results and audit evidence

  ---------------------------------------------------------------------------------------------
  File                                                      Why it should be retained
  --------------------------------------------------------- -----------------------------------
  `outputs/stitching/tracks_stitched_dark.csv`              Final Dark stitched detection
                                                            output

  `outputs/stitching/tracks_stitched_light.csv`             Final Light stitched detection
                                                            output

  `outputs/stitching/selected_merges_dark.csv`              Selected Dark links

  `outputs/stitching/selected_merges_light.csv`             Selected Light links

  `outputs/stitching/assignment_report_dark.json`           Dark assignment counts and mapping

  `outputs/stitching/assignment_report_light.json`          Light assignment counts and mapping

  `outputs/stitching/stitch_candidates_dark.csv`            Candidate-level Dark evidence

  `outputs/stitching/stitch_candidates_light.csv`           Candidate-level Light evidence

  `outputs/stitching/candidate_report_dark.json`            Dark candidate-generation summary

  `outputs/stitching/candidate_report_light.json`           Light candidate-generation summary

  `outputs/stitching/tracklets_dark.csv`                    Dark tracklet descriptors

  `outputs/stitching/tracklets_light.csv`                   Light tracklet descriptors

  `outputs/stitching/tracklet_report_dark.json`             Dark tracklet extraction summary

  `outputs/stitching/tracklet_report_light.json`            Light tracklet extraction summary

  `outputs/stitching/audit_report.json`              Phase 1 matching and fusion-type
                                                            recovery audit

  `outputs/stitching/tracked_dark_stitch_input.csv`         Dark prepared stitching input

  `outputs/stitching/tracked_light_stitch_input.csv`        Light prepared stitching input

  `outputs/stitching/review_dark.csv`    Final Dark manual observations

  `outputs/stitching/review_light.csv`   Final Light manual observations

  ---------------------------------------------------------------------------------------------

Keep the exact review CSVs containing the final `y`/`n` observations. If
the local filenames differ, retain the copies that contain the user's
final review decisions.

### 12.2 Keep --- scripts needed for reproducibility

-   `src/tracking/stitching/prepare_stitching_inputs.py`
-   `src/tracking/stitching/extract_tracklets.py`
-   `src/tracking/stitching/generate_stitch_candidates.py`
-   `src/tracking/stitching/assign_stitched_tracks.py`
-   `src/tracking/stitching/test_stitching_gates.py`
-   `src/tracking/stitching/generate_merge_contact_sheets.py`

Also retain the original B0 tracked detection CSVs and the corresponding
ByteTrack input audit CSVs. They are upstream source data for the
stitching preparation stage.

### 12.3 Safe to remove only after confirming canonical copies

The following are generally disposable if the canonical outputs above
have been verified and backed up:

-   Duplicate copies of the same report or CSV created during repeated
    uploads or downloads, such as files with suffixes `(1)`, `(2)`, etc.
-   Earlier contact-sheet versions that have been superseded by the
    final reviewed sheets, provided the final sheets and review CSVs are
    retained.
-   Temporary debug images and one-off test outputs that are not
    referenced in the final audit.
-   Python cache directories such as `src/tracking/__pycache__/`; these
    are regenerated automatically.

**Do not delete a numbered file solely because it has `(1)` or `(2)` in
its name.** First compare its contents or hashes with the canonical
file. A numbered file may contain a later or corrected version.

### 12.4 Intermediate files: retain if storage allows

The tracklet CSVs, candidate CSVs, and prepared stitching inputs are
intermediate products, but they are valuable evidence for how the final
stitched IDs were produced. They are small compared with video files and
should be retained for research records.

If storage is critically limited, archive these intermediate files
rather than deleting them outright.

### 12.5 Do not delete

-   Original RGB and IR videos.
-   Original B0 tracked detection CSVs.
-   Original fusion outputs or calibration files needed by the wider
    project.
-   Final stitched CSVs.
-   Final selected merge CSVs.
-   Final assignment, candidate, tracklet, and Phase 1 reports.
-   Final manual review CSVs.
-   Production scripts and the synthetic test script.

### 12.6 Important note about manual rejection

The manual review did not automatically remove rejected links from
`tracks_stitched_dark.csv` or `tracks_stitched_light.csv`. Those CSVs
represent the algorithmic Phase 4 output before manual audit decisions.
The review CSVs are the separate record of acceptance/rejection.

If a later project version needs a corrected final identity file, it
must be generated as a new, separately named artifact. Do not silently
overwrite the existing Phase 4 outputs.

------------------------------------------------------------------------

## 13. Reproducibility commands

Run these from the project root in PowerShell. Adjust paths only if the
project uses a different directory layout.

### Phase 1 --- prepare inputs

``` powershell
python src/tracking/prepare_stitching_inputs.py
```

Use the actual script's required arguments if its local version defines
them.

### Phase 2 --- extract tracklets

``` powershell
python src/tracking/extract_tracklets.py `
  --input "outputs/stitching/tracked_dark_stitch_input.csv" `
  --scene dark `
  --output-dir "outputs/stitching" `
  --fps 25

python src/tracking/extract_tracklets.py `
  --input "outputs/stitching/tracked_light_stitch_input.csv" `
  --scene light `
  --output-dir "outputs/stitching" `
  --fps 25
```

### Phase 3 --- generate candidates

``` powershell
python src/tracking/generate_stitch_candidates.py `
  --input "outputs/stitching/tracklets_dark.csv" `
  --scene dark `
  --output-dir "outputs/stitching" `
  --fps 25

python src/tracking/generate_stitch_candidates.py `
  --input "outputs/stitching/tracklets_light.csv" `
  --scene light `
  --output-dir "outputs/stitching" `
  --fps 25
```

### Phase 4 --- assign and stitch

``` powershell
python src/tracking/assign_stitched_tracks.py `
  --tracklets "outputs/stitching/tracklets_dark.csv" `
  --candidates "outputs/stitching/stitch_candidates_dark.csv" `
  --input "outputs/stitching/tracked_dark_stitch_input.csv" `
  --scene dark `
  --output-dir "outputs/stitching"

python src/tracking/assign_stitched_tracks.py `
  --tracklets "outputs/stitching/tracklets_light.csv" `
  --candidates "outputs/stitching/stitch_candidates_light.csv" `
  --input "outputs/stitching/tracked_light_stitch_input.csv" `
  --scene light `
  --output-dir "outputs/stitching"
```

### Phase 5 --- synthetic gate tests

``` powershell
python src/tracking/test_stitching_gates.py
```

Expected result:

``` text
RESULT: 6/6 tests passed
```

The visual audit is a manual step. The final reviewed `y`/`n`
observations are stored separately in the review CSVs.

------------------------------------------------------------------------

## 14. Completion statement

The offline stitching process was completed for the Dark and Light
scenes. The implementation produced stitched outputs, passed the
structural integrity checks and six synthetic candidate-generation
tests, and underwent manual review of all selected merges.

The final observed merge precision was 100% for the Dark scene (3/3
accepted) and 42.5% for the Light scene (17/40 accepted). The weaker
Light-scene result is retained as a limitation associated, in the user's
observations, with the higher crowd density, overlapping people, and
rapid person entry/exit transitions. Limited GPU resources are also
recorded as a project constraint.

No post-audit correction was performed. The final record preserves both
the successful and unsuccessful outcomes.

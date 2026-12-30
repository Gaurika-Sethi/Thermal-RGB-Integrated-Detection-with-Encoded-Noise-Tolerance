# Day 5 --- ByteTrack Second-Pass Patch Audit

**Project:** Thermal-RGB Integrated Detection with Encoded Noise
Tolerance\
**Audit stage:** Day 5, second-pass ByteTrack patch\
**Status:** Patch validation passed; row-level impact audit pending\
**Canonical baseline:** Original B0 outputs remain unchanged

------------------------------------------------------------------------

## 1. Purpose

This work investigated and corrected a class-indexing bug in the second
association pass of the vendored ByteTrack implementation.

ByteTrack separates detections into high-score and low-score groups. The
low-score group is used in a second association pass to match existing
tracks.

The second-pass detection boxes were selected using `inds_second`, but
their class labels were incorrectly selected using `remain_inds`, which
belongs to the high-score group.

The detection and class arrays could therefore have different lengths.
The subsequent `zip()` silently stopped at the shorter array, so some
low-score detections were not converted into second-pass `STrack`
objects.

## 2. Implementation and safeguards

The installed package was copied into:

`src/tracking/vendor/bytetracker_patched/`

The project uses this vendored copy rather than modifying the package
inside the virtual environment's `site-packages`.

A separate runner was used for the experiments:

`src/tracking/run_bytetrack_phase2.py`

The original runner and original B0 CSV files were not overwritten.

Tracking parameters were held constant:

  Parameter          Value
  ---------------- -------
  `track_thresh`      0.45
  `track_buffer`        25
  `match_thresh`      0.80
  `frame_rate`          25

The new-track threshold remains `track_thresh + 0.1`, as in the existing
implementation.

## 3. Bug and patch

### Original code

``` python
clss_keep = classes[remain_inds]
clss_second = classes[remain_inds]
```

### Corrected code

``` python
clss_keep = classes[remain_inds]
clss_second = classes[inds_second]

assert len(clss_second) == len(dets_second), (
    "Second-pass detection/class mismatch: "
    f"{len(dets_second)} detections vs "
    f"{len(clss_second)} classes"
)
```

The functional correction is changing the class-label selection from
`remain_inds` to `inds_second`. The assertion ensures that each
second-pass detection has a corresponding class label, making future
mismatches explicit instead of allowing `zip()` to silently truncate the
inputs.

## 4. Unpatched baseline reproduction

The unpatched vendored tracker was instrumented to count second-pass
mismatches and the number of detections that could be omitted by
`zip()`.

It was run against the same Dark and Light audit inputs and compared
with the established B0 outputs.

  Metric                            Light   Dark
  ------------------------------ -------- ------
  Input detections                 19,985    882
  B0 tracked rows                  14,647    844
  Unpatched tracked rows           14,647    844
  B0 unique track IDs                 288      8
  Unpatched unique track IDs          288      8
  Mismatch frames                     439     12
  Detections silently dropped         559     12
  Maximum dropped in one frame          4      1
  Exact B0 CSV match                  Yes    Yes

**Finding:** The unpatched vendored implementation reproduced B0 exactly
for both datasets, including complete CSV row content and order. This
established that vendoring and instrumentation had not changed baseline
behaviour.

The observed truncation total was 571 detections across the two audit
runs: 559 Light and 12 Dark.

## 5. Synthetic verification

A controlled two-frame test was run against the vendored tracker.

-   Frame 1 contained one detection with confidence `0.90`, creating a
    confirmed track.
-   Frame 2 contained one high-score detection (`0.90`) and three
    low-score detections (`0.20`, `0.25`, and `0.30`).
-   The configured `track_thresh` was `0.45`.

In the unpatched implementation, the second pass had three detection
boxes but only one class label. `zip()` would therefore construct only
one second-pass detection object and omit two.

After patching:

  Check                    Result
  ---------------------- --------
  Low-score detections          3
  Mismatch frames               0
  Detections dropped            0
  Maximum mismatch              0
  Output tracks                 1
  Test                     Passed

The test demonstrates that the corrected class indexing aligns the three
low-score detections with three class labels. The output track count is
not a measure of how many low-score detections were matched; the
alignment diagnostics are the relevant proof.

## 6. Patched real-data results

The patched tracker was run using the same inputs and tracking
parameters.

  Metric                            Light     Dark
  ------------------------------ -------- --------
  Input detections                 19,985      882
  Unpatched tracked rows           14,647      844
  Patched tracked rows             14,840      852
  Change in tracked rows             +193       +8
  Unpatched unique IDs                288        8
  Patched unique IDs                  288        8
  Unpatched mismatch frames           439       12
  Unpatched detections dropped        559       12
  Patched mismatch frames               0        0
  Patched detections dropped            0        0
  Patched maximum mismatch              0        0
  Patched validation               Passed   Passed

### Track continuity metrics

  --------------------------------------------------------------------------
  Metric                  Light  Light patched Dark unpatched   Dark patched
                      unpatched                               
  -------------- -------------- -------------- -------------- --------------
  Tracks with               186            181              7              7
  internal gaps                                               

  Total internal          2,458          2,323            119            111
  missing frames                                              

  Mean track              50.86          51.53         105.50         106.50
  length                                                      

  Output/input           0.7329         0.7426         0.9569         0.9660
  ratio                                                       
  --------------------------------------------------------------------------

The number of unique track IDs remained 288 for Light and 8 for Dark.
The patched outputs contain more tracked rows, and the reported gap
metrics decreased.

These aggregate results do not establish that every additional tracked
row is a correct detection or that identity assignments improved. They
describe the measured change in tracker output.

## 7. Output files

### Unpatched Phase 2 outputs

-   `outputs/patching/phase2/light_unpatched.csv`
-   `outputs/patching/phase2/dark_unpatched.csv`
-   `outputs/patching/phase2/light_metrics.csv`
-   `outputs/patching/phase2/dark_metrics.csv`

### Patched outputs

-   Light: `outputs/patching/light_patched.csv`
-   Dark: `outputs/patching/dark_patched.csv`
-   Light metrics: `outputs/patching/light_metrics.csv`
-   Dark metrics: `outputs/patching/dark_metrics.csv`

### Canonical B0 files

-   `outputs/tracked_detections_llvip_light_B0.csv`
-   `outputs/tracked_detections_llvip_dark_B0.csv`

The canonical B0 files were not overwritten.

## 8. Interpretation and decision

The patch fixes the second-pass detection/class alignment defect. The
synthetic test passes, and the patched real-data runs report zero
mismatches and zero detections dropped by the measured `zip()`
truncation mechanism.

The patch changes tracker outputs:

-   Light: 193 additional tracked rows.
-   Dark: 8 additional tracked rows.
-   Unique track ID counts remain unchanged in both datasets.

Because the output changed, the patched results must be treated as a
separate tracker variant. The original B0 outputs remain the canonical
baseline for work that depends on the previously established IDs and
results.

## 9. Remaining audit work

The comparison performed so far established that the patched CSV shapes
differ from B0. It did **not** yet identify the exact added and removed
rows, determine which existing track IDs are affected, or verify whether
any previously tracked detection changed its assigned ID.

A row-level comparison is therefore still required before making claims
about identity preservation or the correctness of the additional tracked
rows.

The final `PATCH_NOTES.md` should also record the exact installed
package version and patch date after these are verified from the
environment and project record. The intended package version is 0.3.2,
but it has not been independently confirmed by the results recorded in
this audit.

------------------------------------------------------------------------

**Current conclusion:** The second-pass class-indexing patch is
synthetically validated and removes the measured class/detection length
mismatches on both real audit datasets. It changes the resulting
tracked-row counts, while preserving the number of unique IDs. B0
remains untouched and canonical pending the separate row-level impact
audit.

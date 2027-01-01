# Thermal-RGB Integrated Detection with Encoded Noise Tolerance
## Anomaly Detection — Day 1 Specification (`spec-v1`)

**Phase:** Anomaly Detection  
**Day:** 1 — Formal specification and evaluation protocol  
**Status:** Draft specification for review; no anomaly detector implemented  
**Active development branch:** `anomaly-detection`  
**Reference tracker:** Original B0 ByteTrack outputs  
**Primary dataset:** LLVIP paired visible-light / infrared sequences

---

## 1. Purpose and scope

This document defines the first version of the track-based pedestrian-motion anomaly detection specification. The module will consume pedestrian tracks produced by the existing RGB–IR detection, adaptive-fusion, and original B0 ByteTrack pipeline.

The initial motion categories are:

1. Running
2. Erratic pacing
3. Loitering
4. Sudden stop or fall-like motion

The purpose is to identify **motion patterns that are unusual relative to a calibrated reference of normal pedestrian motion**. An alert is a motion-pattern flag, not a judgement about a person's intent or character.

### 1.1 Architectural boundary

The anomaly module is downstream of the existing tracking pipeline:

```text
RGB detections ─┐
                ├─> Existing adaptive RGB–IR fusion
IR detections ──┘                 |
                                  v
                         Original B0 ByteTrack
                                  |
                                  v
                      Track-based feature extraction
                                  |
                                  v
                      Continuous anomaly scoring
                                  |
                                  v
                       Quality-gated motion alerts
                                  |
                                  v
                         Offline evaluation
```

The anomaly work must not require changes to the validated fusion algorithm or replace the active B0 tracker. Experimental ByteTrack patching and offline tracklet stitching are outside the active architecture.

### 1.2 Reference tracking data inspected for this specification

The supplied B0 tracking CSVs were inspected. Both contain the following columns:

```text
frame, x1, y1, x2, y2, track_id, class_id, confidence
```

| Property | LLVIP Light B0 | LLVIP Dark B0 |
|---|---:|---:|
| Rows | 14,647 | 844 |
| Unique track IDs | 288 | 8 |
| Unique observed frames | 6,637 | 810 |
| Frame range | 0–10,443 | 642–2,631 |
| Tracks with fewer than 5 observed frames | 58 | 2 |
| Missing values in supplied CSV | 0 | 0 |

The project notes record the B0 configuration as `track_thresh=0.45`, `track_buffer=25`, `match_thresh=0.80`, and `frame_rate=25 FPS` for the Light and Dark baseline runs.

These counts describe the supplied tracking outputs. They are not tracking-accuracy or anomaly-detection results.

### 1.3 Tracking limitations relevant to anomaly detection

- A `track_id` is a tracker identity, not guaranteed ground-truth person identity.
- Track fragmentation and missing observations can interrupt a trajectory.
- A gap between observations must not be treated as continuous observed motion.
- A track gap alone does not establish occlusion.
- The previously investigated prediction-residual logger is documented as provisional/unverified in the project notes. Its residual values are **excluded** from this specification, feature extraction, calibration, and evaluation.
- The current B0 CSVs contain bounding boxes, frame indices, track IDs, class IDs, and detection confidence. They do not contain ground-truth pedestrian behaviour labels.

---

## 2. Coordinate and time conventions

All tracked bounding boxes are represented in the RGB coordinate system used by the fused detections and ByteTrack.

For a bounding box at frame \(f_t\):

\[
B_t=(x_{1,t},y_{1,t},x_{2,t},y_{2,t})
\]

Width, height, centre, and foot point are:

\[
W_t=x_{2,t}-x_{1,t}
\]

\[
H_t=y_{2,t}-y_{1,t}
\]

\[
C_t=\left(\frac{x_{1,t}+x_{2,t}}{2},
           \frac{y_{1,t}+y_{2,t}}{2}\right)
\]

\[
P_t=\left(\frac{x_{1,t}+x_{2,t}}{2},y_{2,t}\right)
\]

The **foot point** \(P_t\) is the bottom-centre of the bounding box. It is used as the image-plane proxy for the pedestrian's ground-contact location.

### 2.1 Time base

For frame rate \(F\) frames per second and frame indices \(f_{t-1}\), \(f_t\):

\[
\Delta t=\frac{f_t-f_{t-1}}{F}
\]

Use actual frame-index differences, not an assumption that every pair of consecutive CSV rows is one frame apart.

The recorded B0 runs use 25 FPS. The implementation must still make frame rate an explicit input/configuration value rather than silently hard-coding it.

### 2.2 Interpretation of normalized speed

The specified speed unit, body-heights per second (BH/s), is an **image-plane normalized motion measure**:

\[
\frac{\text{pixel displacement}/\text{second}}
     {\text{bounding-box height in pixels}}
\]

It is not a calibrated physical speed in metres per second. The camera is not assumed to provide a ground-plane metric reconstruction.

### 2.3 Observation gaps

A displacement across a gap can be calculated as an average displacement over the elapsed time, but it must not be treated as evidence of the unobserved path between the two observations.

For temporal features requiring continuity, a gap exceeding the calibrated maximum permissible gap invalidates or splits the affected window. The gap limit is a candidate constant to be set from normal data on Day 11.

---

## 3. Formal motion features

Features are calculated per track over defined temporal windows. A feature is undefined when its mathematical or data-quality preconditions are not met; undefined values must not silently be replaced with zero.

### 3.1 Normalized speed

For two valid observations:

\[
d_t=\|P_t-P_{t-1}\|_2
\]

\[
\bar H_t=\frac{H_t+H_{t-1}}{2}
\]

\[
\boxed{v_t=\frac{d_t}{\Delta t\,\bar H_t}}
\]

where \(\Delta t>0\) and \(\bar H_t>0\).

**Unit:** body-heights per second (BH/s).

Use the mean height of the two bounding boxes to normalize the displacement. Speed is invalid if the elapsed time or mean height is non-positive, the boxes are invalid, or the observation gap fails the applicable quality gate.

A running candidate is based on speed sustained over a calibrated duration, not a single high-speed sample.

### 3.2 Turn rate

Let consecutive foot-point displacement vectors be:

\[
D_{t-1}=P_{t-1}-P_{t-2},\qquad
D_t=P_t-P_{t-1}
\]

The unsigned direction-change angle is:

\[
\theta_t=
\cos^{-1}\left(
\operatorname{clip}
\left(
\frac{D_{t-1}\cdot D_t}
{\|D_{t-1}\|_2\|D_t\|_2},-1,1
\right)
\right)
\]

The turn rate is:

\[
\boxed{\omega_t=\frac{|\theta_t|}{\Delta t_{\text{turn}}}}
\]

where \(\Delta t_{\text{turn}}\) is the elapsed time between the two direction-vector observations, defined consistently by the implementation.

**Unit:** radians per second.

Turn rate is undefined when either displacement vector is too small to provide a stable direction. A minimum displacement guard is therefore required. The guard is a candidate constant for Day 11 calibration.

### 3.3 Trajectory tortuosity

For \(n\) valid foot-point observations in a window:

\[
L=\sum_{i=2}^{n}\|P_i-P_{i-1}\|_2
\]

\[
D=\|P_n-P_1\|_2
\]

\[
\boxed{T=\frac{L}{D}}
\]

where \(L\) is cumulative observed path length and \(D\) is endpoint displacement.

For a valid non-degenerate path, \(T\geq1\), subject to numerical precision.

**Minimum-path and displacement guards:**

- Require at least the calibrated minimum number of valid observations.
- Require cumulative path length \(L\) to exceed a minimum path-length threshold.
- Require endpoint displacement \(D\) to exceed a minimum displacement threshold before division.
- If \(D\) is too small, mark tortuosity undefined; do not divide by an epsilon and produce an arbitrarily large score.
- Do not interpolate through long tracking gaps and call the interpolated path observed.

A high tortuosity value indicates an indirect observed path. It does not, by itself, prove erratic behaviour.

### 3.4 Dwell radius

For a window of foot-point observations \(P_1,\ldots,P_n\), define the component-wise median centre:

\[
C_d=\left(
\operatorname{median}(x_1,\ldots,x_n),
\operatorname{median}(y_1,\ldots,y_n)
\right)
\]

The dwell radius is the median radial distance from this centre:

\[
R_d=\operatorname{median}_{i}
\left(\|P_i-C_d\|_2\right)
\]

Normalize by the median bounding-box height in the same window:

\[
\boxed{R_{dn}=
\frac{R_d}{\operatorname{median}(H_1,\ldots,H_n)}}
\]

This is a dimensionless image-plane radius expressed relative to apparent body height.

Loitering evidence requires both a sufficiently small normalized dwell radius and a sufficiently long dwell duration. A small radius over a short interval is not enough.

### 3.5 Bounding-box aspect-ratio change

For each valid bounding box:

\[
AR_t=\frac{W_t}{H_t}
\]

For a selected temporal separation \(k\):

\[
\boxed{\Delta AR_t=
\left|\log\left(\frac{AR_t}{AR_{t-k}}\right)\right|}
\]

This is a dimensionless measure of relative aspect-ratio change. Both aspect ratios must be positive and finite.

An abrupt aspect-ratio change may support a posture-change hypothesis. It can also result from detector jitter, partial occlusion, viewpoint, or box-localization changes. It is not a fall detector on its own.

---

## 4. Motion-category definitions

The categories describe observable motion patterns. They are not mutually exclusive physical explanations, and more than one category score may be elevated for the same track window.

### 4.1 Running

A running candidate is a track window in which normalized speed is elevated relative to the normal-motion reference and remains elevated for a minimum persistence duration.

Required evidence:

- Valid normalized speed observations.
- Speed above a calibrated running threshold.
- Persistence over a calibrated duration or number of valid observations.
- No disqualifying tracking gap in the evaluated interval.

A single high-speed sample is insufficient. The system does not infer urgency, intent, or danger from running.

### 4.2 Erratic pacing

An erratic-pacing candidate is a track window with repeated, irregular changes in movement direction and a sufficiently indirect trajectory.

Evidence may include:

- Elevated turn rate over multiple valid direction changes.
- Elevated trajectory tortuosity.
- Sufficient cumulative path length to avoid classifying stationary jitter as pacing.
- Valid temporal continuity across the feature window.

A single turn, a smooth curved path, or noisy foot-point movement alone is insufficient.

### 4.3 Loitering

A loitering candidate is a track that remains within a restricted spatial region for a sustained period.

Required evidence:

- Normalized dwell radius below a calibrated upper threshold.
- Dwell duration above a calibrated minimum duration.
- Sufficient valid observations and acceptable tracking continuity.

The system reports prolonged spatial occupancy. It does not infer why a person remains in an area or whether that behaviour is inappropriate.

### 4.4 Sudden stop or fall-like motion

This category contains two separately described patterns. They must remain distinguishable in the output.

#### A. Sudden stop

A sudden-stop candidate requires:

1. Evidence of movement before the transition, above a calibrated minimum preceding-speed threshold.
2. A rapid reduction to a calibrated near-stationary speed range.
3. Persistence below the stopping-speed threshold for a calibrated duration.
4. Valid observations across the transition and persistence interval.

This prevents a track that was already stationary from being labelled as having suddenly stopped.

#### B. Fall-like motion

A fall-like candidate is a rapid apparent posture/geometry transition supported by bounding-box changes over time.

Possible supporting evidence:

- Abrupt relative aspect-ratio change.
- Abrupt bounding-box height or width change.
- A temporally consistent change in the tracked box geometry.

Aspect-ratio change alone is not sufficient to confirm a fall. The system must use the label **fall-like motion** or **possible fall-related motion**, not “confirmed fall,” unless independent ground-truth evidence supports that claim.

---

## 5. Continuous anomaly score

### 5.1 Feature-level normalization

The system must produce a continuous score in \([0,1]\), not only a binary threshold result.

For each feature, estimate a reference empirical cumulative distribution function (ECDF) from the designated normal calibration data:

\[
\hat F_j(x)=
\frac{\#\{x_i\leq x\}}{N_j}
\]

For a feature where unusually high values are evidence of a category:

\[
s_j^{\text{high}}(x)=\hat F_j(x)
\]

For a feature where unusually low values are evidence:

\[
s_j^{\text{low}}(x)=1-\hat F_j(x)
\]

The direction must be declared per feature and category. For example, high speed may support running, while low dwell radius and low speed may support loitering.

The ECDF score is a relative extremeness score with respect to the normal reference distribution. It is not a probability that an anomaly has occurred.

### 5.2 Category scores

For category \(c\), combine its relevant feature scores:

\[
S_c(t)=\sum_{j\in J_c}w_{cj}s_{cj}(t)
\]

subject to:

\[
w_{cj}\geq0,\qquad
\sum_{j\in J_c}w_{cj}=1
\]

where \(J_c\) is the declared feature set for category \(c\).

The initial feature-to-category mapping is:

| Category | Primary evidence |
|---|---|
| Running | Normalized speed and persistence |
| Erratic pacing | Turn rate, tortuosity, and path-length guard |
| Loitering | Normalized dwell radius and dwell duration |
| Sudden stop | Pre-transition speed, speed reduction, and persistence |
| Fall-like motion | Aspect-ratio change and supporting box-geometry change |

Weights are design parameters and must be documented. They must not be described as learned or optimized unless an actual training/selection procedure is performed.

### 5.3 Overall score and category

For the set of valid category scores:

\[
\boxed{S(t)=\max_{c\in\mathcal C_{\mathrm{valid}}}S_c(t)}
\]

The associated category is:

\[
c^*(t)=\arg\max_{c\in\mathcal C_{\mathrm{valid}}}S_c(t)
\]

If no category has enough valid feature evidence, the result is **unevaluable**, not a zero anomaly score.

The score is continuous in \([0,1]\). A binary alert is generated only after applying a calibrated category/overall threshold and the corresponding persistence and quality conditions.

### 5.4 Missing features

- Do not replace undefined features with zero.
- Do not allow a category score to be computed from an arbitrary or changing subset of features without documenting the rule.
- The required feature set for each category and the minimum valid-feature coverage are candidate specification constants.
- If required evidence is missing, mark that category/window unevaluable.

---

## 6. Quality gates

Quality gates determine whether a track window can be evaluated. Failure of a quality gate must not be interpreted as normal behaviour or an anomaly.

The initial gates are:

1. **Valid box geometry:** finite coordinates, \(x_2>x_1\), and \(y_2>y_1\).
2. **Valid class:** retain pedestrian/person detections according to the existing class convention (`class_id=0` in the supplied B0 CSVs).
3. **Valid confidence:** finite confidence in the expected range; a minimum confidence may be applied after calibration.
4. **Minimum box height:** reject boxes too small for stable body-height normalization.
5. **Minimum track observations:** require enough observations for the requested temporal features.
6. **Minimum track/window duration:** do not evaluate a category before its required temporal evidence exists.
7. **Maximum observation gap:** split or invalidate feature windows that cross an excessive gap.
8. **Direction stability:** reject turn-rate samples whose displacement vectors are too small.
9. **Tortuosity guard:** enforce minimum path length and minimum endpoint displacement.
10. **Aspect-ratio validity:** require positive, finite width and height and a valid comparison interval.
11. **Temporal continuity:** do not treat missing frames as observed motion or silently interpolate long gaps.
12. **Feature availability:** require the category's declared minimum feature coverage.

Quality-gate failures should be recorded with a reason where practical, such as `invalid_box`, `short_track`, `long_gap`, `insufficient_path`, or `undefined_feature`.

---

## 7. Evaluation protocol

Evaluation requires annotated ground-truth intervals for the in-scope motion categories. The supplied B0 tracking CSVs contain no such behaviour labels, so they cannot by themselves establish AUC, event recall, or false-alert performance.

Calibration data, development data, and final evaluation data must be kept distinct. Do not tune normal reference distributions or alert thresholds on the final evaluation set.

### 7.1 Pooled frame-level AUC

Calculate ROC AUC by pooling all **evaluable, labelled frames** across the evaluation videos.

Each evaluated frame must have:

- A ground-truth binary label for the declared evaluation target.
- A continuous anomaly score.
- A documented rule for assigning track/window scores to frames.

Report the pooled frame-level AUC and the number of positive and negative evaluable frames.

AUC is undefined if the evaluated set contains only one ground-truth class.

### 7.2 In-scope frame-level AUC

Calculate a second frame-level AUC restricted to the declared in-scope population:

- The four specified motion categories and their annotated event intervals.
- Their eligible normal comparison frames.

Exclude out-of-scope behaviour rather than silently treating it as normal. Document the exact inclusion/exclusion and frame-labelling rules before evaluation.

Report the number of positive and negative evaluable frames and the resulting AUC. This is a separate metric from pooled frame-level AUC.

### 7.3 Event recall with Wilson confidence interval

An event is a ground-truth annotated occurrence with a category and start/end frame or timestamp.

A ground-truth event is detected when an alert of the corresponding category satisfies the predeclared temporal-overlap/matching rule.

\[
\text{Event Recall}=
\frac{\text{Number of matched ground-truth events}}
{\text{Total eligible ground-truth events}}
\]

Report:

- Matched events.
- Total eligible events.
- Event recall.
- 95% Wilson confidence interval.

For \(x\) detected events out of \(n\) eligible events, with \(z=1.96\) for a 95% interval:

\[
\text{Wilson centre}=
\frac{\hat p+\frac{z^2}{2n}}{1+\frac{z^2}{n}}
\]

\[
\text{Wilson half-width}=
\frac{z}{1+\frac{z^2}{n}}
\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}
\]

where \(\hat p=x/n\). If \(n=0\), event recall and its interval are undefined.

The event matching tolerance and overlap rule must be fixed before final evaluation.

### 7.4 False alerts per minute

\[
\boxed{
\text{False Alerts/Minute}=
\frac{\text{Number of false alert episodes}}
{\text{Evaluated video duration in minutes}}
}
\]

Alert episodes are merged when alerts:

- Belong to the same `track_id`.
- Have the same alert category.
- Occur within 1 second of one another.

The one-second merge interval is fixed by this protocol. It is not a Day 11 normal-data calibration parameter.

Count a merged episode as false when it does not match an eligible ground-truth event under the declared event-matching rule.

Use the total eligible evaluated video duration as the denominator. Report excluded/unevaluable intervals separately and state the duration convention.

---

## 8. Calibration and constants register

All thresholds and window-related constants listed below remain provisional until Day 11. Day 1 defines what each constant controls; it does not assign final numerical values.

| Constant | Purpose | Day 11 treatment |
|---|---|---|
| Frame rate | Converts frame differences to seconds | Verify against video metadata |
| Feature window length | Temporal feature calculation | Select from normal data |
| Minimum valid observations | Feature/window eligibility | Select from normal data |
| Maximum permissible frame gap | Prevents bridging track interruptions | Select from normal data |
| Minimum valid box height | Stable body-height normalization | Select from normal data |
| Minimum confidence | Detection quality gate | Select from normal data |
| Minimum displacement for direction | Stable turn-rate calculation | Select from normal data |
| Minimum cumulative path length | Tortuosity guard | Select from normal data |
| Minimum endpoint displacement | Tortuosity denominator guard | Select from normal data |
| Running speed threshold | Running evidence | Select from normal data |
| Running persistence duration | Rejects brief speed spikes | Select from normal data |
| Turn-rate reference/threshold | Erratic-pacing evidence | Estimate from normal data |
| Tortuosity reference/threshold | Erratic-pacing evidence | Estimate from normal data |
| Dwell-radius threshold | Loitering evidence | Estimate from normal data |
| Minimum dwell duration | Loitering evidence | Select from normal data |
| Pre-stop minimum speed | Establishes prior movement | Select from normal data |
| Stopping-speed threshold | Near-stationary state | Select from normal data |
| Stop transition duration | Defines suddenness | Select from normal data |
| Stop persistence duration | Rejects transient slowdowns | Select from normal data |
| Aspect-ratio-change threshold | Fall-like supporting evidence | Estimate from normal data |
| Box width/height change threshold | Fall-like supporting evidence | Estimate from normal data |
| ECDF reference values | Feature normalization | Estimate from normal data |
| Category feature weights | Category score combination | Predeclare and document; not automatically learned from normal data |
| Category/overall score threshold | Alert decision | Set using normal-data false-alert behaviour |
| Minimum feature coverage | Score eligibility | Select from normal data |
| Temporal event-match tolerance | Ground-truth event matching | Freeze before evaluation; not tuned on test data |

**Protocol constant:** alert-merging interval = **1 second**. This value is prescribed by the Day 1 evaluation task and is not calibrated on Day 11.

Day 11 calibration must use normal pedestrian data only for normal-reference distributions and normal-behaviour thresholds. Normal data alone cannot establish event-detection sensitivity or prove that the selected thresholds detect the four target behaviours. Final event performance must be assessed on separately annotated evaluation data.

---

## 9. Non-claim and limitations

The system flags motion patterns that are statistically unusual relative to its reference data. It does **not** claim to identify:

- Suspicious intent or malicious intent.
- Criminal activity.
- Psychological state or motivation.
- Medical conditions.
- A confirmed fall from bounding-box geometry alone.
- A person's purpose for running, stopping, turning, or remaining in an area.

Running, pacing, standing, stopping, and remaining in one place can all be normal activities depending on context.

The module must use wording such as:

- `running-like motion`
- `erratic-pacing-like motion`
- `prolonged stationary occupancy / loitering-pattern alert`
- `sudden-stop alert`
- `fall-like motion`

An alert means that an observable motion pattern crossed a defined statistical/temporal rule. It is not proof of intent or a confirmed real-world incident.

---

## 10. Day 1 completion checklist

- [ ] Confirm the formal definitions and units for all five motion features.
- [ ] Confirm the four motion-category definitions.
- [ ] Confirm the continuous score and feature-direction conventions.
- [ ] Confirm quality-gate and unevaluable-window behaviour.
- [ ] Confirm pooled and in-scope frame-level AUC definitions.
- [ ] Confirm event recall and Wilson interval reporting.
- [ ] Confirm false-alert-per-minute calculation and one-second merging rule.
- [ ] Confirm the Day 11 constants register.
- [ ] Review and approve this document as `spec-v1`.
- [ ] Commit the approved specification on `anomaly-detection`.
- [ ] Create the `spec-v1` tag only after the approved commit is present.

**Day 1 does not implement feature extraction, scoring, alert generation, or evaluation code.** Those activities belong to subsequent roadmap days.

---

## 11. Source and provenance notes

This specification is grounded in the supplied project records:

- `ADAPTIVE_THERMAL_RGB_FUSION_DAYS_09_15.md` — established adaptive-fusion architecture and scene-coordinate context.
- `homography_calibration_notes.md` — scene-specific IR-to-RGB mapping and RGB-coordinate downstream processing.
- `thermal_rgb_day17_day22_notes.md` — B0 tracking configuration, tracking outputs, lifecycle limitations, and residual-logging caveat.
- `BYTETRACK_VALIDATION_REPORT_CORRECTION_UPDATED.md` — short-track definition based on unique observed frames.
- `tracked_detections_llvip_light_B0.csv` and `tracked_detections_llvip_dark_B0.csv` — actual B0 tracking schema and supplied row/track statistics.

No anomaly-detection performance result is claimed in this document. No anomaly labels or ground-truth events were supplied with the two B0 tracking CSVs.

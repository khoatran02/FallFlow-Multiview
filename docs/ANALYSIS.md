# FallFlow Multiview approach review

**Use `global_flow` as the baseline for the next mixed-view experiment and keep `geometry` as a front-camera control.** Whole-person motion raised oblique event F1 from 0.605 to 0.769. Extra regional and rotation-invariant features did not improve on `global_flow` in any view at the study's default threshold. `geometry` detected all 12 front falls with fewer extra alerts than `global_flow`, although its median delay was 0.70 s versus 0.40 s for `global_flow`.

## What the system learns

Each stream runs independently. Multiview training pools examples from several camera placements. There is no synchronization, triangulation or fusion of camera predictions.

1. [Detection and tracking](../fallflow/pipeline.py) use YOLO11n at image size 416 on every third frame and ByteTrack for identity. Sparse Lucas–Kanade flow bridges short detector gaps. The live reader can drop frames under load.
2. [Motion extraction](../fallflow/motion.py) follows Shi–Tomasi corners forward and backward, filters inconsistent tracks and normalizes velocities by elapsed time and reference height. Each track emits about ten samples per second from past observations over 0.2, 0.5, 1 and 2 seconds. Regional features use bands of a box as proxies for body regions.
3. [The study](../study/train.py) fits weighted five-class XGBoost models for bending, falling, lying, normal activity and sitting. It uses 100 boosting rounds and grouped four-fold evaluation. The packaged classifiers were then refit on all data. Replaying a study clip with those classifiers measures in-sample behavior.
4. [The alarm](../fallflow/learning.py#L89) requires the current fall score to reach 0.50 and two hits among the last three samples for that ID. A gap over 450 ms resets the alarm. Sustained low scores for more than 800 ms allow another alert. Scoring matches one alarm onset per labeled fall. Delay is measured from annotated onset to matched alert and excludes misses and compute latency.

### Alarm Confirmation State Machine

```mermaid
stateDiagram-v2
    [*] --> MONITOR
    MONITOR --> WATCH : score >= 0.50 (1 hit in last 3)
    MONITOR --> ALERT : score >= 0.50 and >= 2 hits in last 3 (emit onset)
    WATCH --> ALERT : score >= 0.50 and >= 2 hits in last 3 (emit onset)
    WATCH --> MONITOR : score < 0.50 or gap > 0.45 s
    ALERT --> ALERT : score >= 0.50 (hold active)
    ALERT --> MONITOR : score < 0.50 for > 0.80 s or gap > 0.45 s
```

### Study Assembly vs. Live CLI Inference

```mermaid
flowchart LR
    subgraph Shared["Shared Frame & Feature Path (fallflow/pipeline.py)"]
        RGB["RGB Frames"] --> DET["YOLO11n (stride 3) + ByteTrack"]
        DET --> FEAT["BoxHistory + Fwd/Bwd LK Flow + Invariant (~10 Hz)"]
    end

    subgraph Study["Offline Study (study/)"]
        FEAT --> ONE["Select 1 Primary Track/Frame (max conf - 0.5*age)"]
        ONE --> CV["4-Fold Grouped XGBoost (OOF Scores & TreeSHAP)"]
        CV --> MATCH["1:1 Fall Onset Matching & Threshold Audit"]
    end

    subgraph Live["CLI Inference (fallflow/__main__.py)"]
        FEAT --> ALL["Evaluate Every Active Track ID"]
        ALL --> FULL["Full-Data Model Bundle (models/*)"]
        FULL --> ALRT["Per-ID Alarm State Machine -> Overlay & JSONL"]
    end
```

## Reproduced event F1

| Model and cumulative inputs | Columns | URFD front | Le2i oblique | URFD overhead |
|---|---:|---:|---:|---:|
| `geometry` · Box geometry | 50 | **0.800** | 0.605 | 0.519 |
| `global_flow` · Add whole-person flow | 126 | 0.688 | **0.769** | **0.643** |
| `regional_flow` · Add regional flow | 162 | 0.667 | 0.698 | 0.519 |
| `rotation_invariant` · Add planar invariants | 198 | 0.688 | 0.732 | 0.593 |

[Metrics](results/metrics.csv) cover 72 clips, 5,353 overlapping samples and 28 distinct falls. The same 12 URFD falls appear in front and overhead views and stay together across folds. Le2i splits hold out subjects. URFD splits hold out recordings or paired events, with no guarantee of unseen people.

[TreeSHAP](results/shap.csv) ranks peak motion energy over two seconds first for `global_flow`'s fall margin in every view. The top features describe model behavior. They do not establish causal importance. `rotation_invariant`'s [invariance](../fallflow/invariant.py) assumes the same matched points under a shared planar transformation. Camera perspective, occlusions and detection changes violate that assumption. All three [paired bootstrap intervals for `rotation_invariant` minus `regional_flow`](results/uncertainty.csv) include zero. The resampling uses fixed predictions. A smaller input vector also does not establish lower runtime because the current inference pipeline computes all feature families for these bundles.

## Where `global_flow` fails

- **Repeated alerts.** Of the 9 front and 8 oblique false positives in [the event log](results/events.csv), 8 were repeat alarms during already matched falls. Six of those eight used another track ID. In front clip fall-10, IDs 1, 3 and 2 raised alerts at 1.4, 3.9 and 4.3 seconds. Test short-term reassociation before issuing another alert. Preserve separate alarms for different people.
- **Missed tracking and late alerts.** On Le2i, `global_flow` detected 15 of 16 falls with 8 extra alarms and a 0.43 s median delay. [Coverage](../data/inputs/coverage.csv) shows zero samples during the fall in le-H18. Changing the classifier cannot recover that event from these features. The labels combine OmniFall codes 1 and 2. Alerts on le-C14 and le-H20 first occurred in the second phase, over 2.5 seconds after onset. This experiment does not demonstrate pre-impact prediction.
- **Overhead evidence is weak.** All 12 clips contain falls. `global_flow` predicted fall on all 76 tracked normal windows from four clips. The overhead labels reuse approximate front-camera timing. Moving the onset by 200 ms changes `global_flow`'s event F1 from 0.643 to 0.714 for earlier labels or 0.571 for later labels. Collect separately timestamped overhead falls and extended everyday activity before estimating false alarms per hour.
- **Room and deployment differences.** In the [inventory](../data/inputs/videos.csv), all 12 selected Coffee_room_01 and Home_01 clips contain falls. All 16 Le2i negative clips come from the other two scenes. The [chair filter](../fallflow/filter_coffee.py) uses room-specific coordinates. Front-only training drops `global_flow`'s oblique F1 to [0.583](results/transfer.csv). Room, person, data source and camera angle vary together. [Study assembly](../study/assemble.py#L76) selects one main track per frame, while [CLI inference](../fallflow/__main__.py#L73) evaluates every active ID. Test all tracks on unseen rooms and multi-person recordings.

## Exploratory threshold check

I compared `global_flow`'s fixed 0.50 cutoff with a cutoff chosen separately inside each outer training split. [The audit](../study/threshold_audit.py) rotates the remaining three folds for validation, pools inner predictions and maximizes mean event F1 across views over 0.10 to 0.95 in steps of 0.05. When only one group contains lying examples in the outer training split, that group stays in inner training so all five classes remain available. Outer test groups stay untouched. Folds 0 through 3 selected 0.80, 0.95, 0.85 and 0.85.

| View | Default TP / FP / FN | Selected TP / FP / FN | Selected F1 | Median delay, default → selected |
|---|---:|---:|---:|---:|
| Front | 11 / 9 / 1 | 12 / 2 / 0 | 0.923 | 0.400 → 0.600 s |
| Oblique | 15 / 8 / 1 | 13 / 4 / 3 | 0.788 | 0.430 → 0.534 s |
| Overhead | 9 / 7 / 3 | 7 / 6 / 5 | 0.560 | 0.800 → 0.867 s |

A higher threshold can even recover a fall under the onset rule. In fall-08 the default alarm started 67 ms before the annotation, so it counted as both an extra alarm and a miss. At 0.95 the alarm started 633 ms after onset and matched. The trade-off in other views argues against raising the global default. `global_flow` and this experiment were chosen after examining the study. Validate an explicit recall and delay target on independent footage before choosing a deployment cutoff.

## Reproduction

From the repository root after installing the [dependencies](../README.md), run the following commands. The study writes to a separate directory to preserve the original results.

```bash
python -m unittest -v
python -m study.train --transfer
python -m study.report
python -m study.threshold_audit
```

Before restructuring, all ten original tests passed. The rerun from the supplied feature matrix matched all nine output CSVs, the four model and metadata pairs, and the four SHAP arrays byte for byte. The tests replay one front clip using cached detections. The threshold audit writes runs/threshold_audit/events.csv. Verification used Python 3.14, pandas 2.3.3, scikit-learn 1.9.1 and XGBoost CPU 3.1.3. After restructuring, all 12 tests passed, including the five reference table comparisons and dashboard generation. An inference check with YOLO11n and model `global_flow` processed all 130 frames of the supplied front clip fall-11. The full 72-video detector pass, live throughput and new-camera performance remain untested.

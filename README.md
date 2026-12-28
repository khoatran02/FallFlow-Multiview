# FallFlow Multiview

FallFlow detects falls in RGB video using YOLO11n, ByteTrack, sparse optical flow, and XGBoost. Each camera stream is processed independently without cross-camera synchronization or fusion. See the [methodology review](docs/ANALYSIS.md) and [reference metrics](docs/results/metrics.csv).

| Directory | Contents |
|---|---|
| `fallflow/` | CLI, person detection, tracking, feature extraction, classification, and alerting |
| `models/` | Four trained XGBoost model bundles (`geometry`, `global_flow`, `regional_flow`, `rotation_invariant`) |
| `data/` | Two sample clips in `videos/`, 72 cached YOLO detection JSONs in `detections/`, and dataset manifests, labels, and feature matrix in `inputs/` |
| `study/` | Dataset download, detection caching, feature extraction, grouped cross-validation, TreeSHAP, threshold audit, and dashboard generation |
| `demos/` | Comparison video rendering from out-of-fold predictions |
| `tests/` | Pipeline and reproducibility unit tests |
| `docs/` | Analysis report and five reference result tables |
| `runs/` | Generated runtime outputs (ignored by Git) |

## Method Overview

Each camera stream runs independently through a causal per-track pipeline: person detection and tracking, multi-scale motion/geometry feature extraction at ~10 Hz, five-class XGBoost scoring, and temporal alarm confirmation.

```mermaid
flowchart LR
    subgraph Input["1. Input & Tracking (per camera)"]
        V["RGB Stream (File / Webcam / RTSP)"] --> D["YOLO11n (imgsz 416, stride 3)"]
        D --> F["Optional Coffee_room Chair Filter"]
        F --> BT["ByteTrack Person IDs"]
        BT --> LK["Short LK Bridge (<= 0.42 s on missed detections)"]
    end

    subgraph Features["2. Causal Features (~10 Hz; 0.2 / 0.5 / 1.0 / 2.0 s)"]
        LK --> G["Box Geometry (50 cols)"]
        LK --> OF["Shi-Tomasi + Fwd/Bwd LK Flow"]
        OF --> GF["Whole-Person Flow (+76 cols)"]
        OF --> RF["3-Band Regional Flow (+36 cols)"]
        OF --> RI["Planar Invariants (+36 cols)"]
    end

    subgraph Decision["3. Classification & Alerting (per track ID)"]
        G --> XGB["5-Class XGBoost (bend, fall, lie, normal, sit)"]
        GF --> XGB
        RF --> XGB
        RI --> XGB
        XGB --> ALM["Alarm Confirmation (p_fall >= 0.50, >= 2 of last 3)"]
        ALM --> OUT["preview.mp4 & events.jsonl"]
    end
```

### Ablation & Grouped 4-Fold Study Pipeline

The study evaluates four cumulative feature bundles under the same leak-free 4-fold grouped split (keeping paired URFD cameras and Le2i subjects strictly together):

```mermaid
flowchart TD
    DATA["72 Clips / 5,353 Causal Windows (36 Unique Groups)"] --> SPLIT["Deterministic 4-Fold Grouped Split (18 clips/fold)"]
    SPLIT --> MIX["Mixed-View Training (3 folds, all views)"]
    SPLIT --> TRF["Transfer Training (3 folds, URFD front only)"]

    subgraph Bundles["Cumulative Feature Bundles"]
        M1["geometry (50)"] --> M2["global_flow (126)"]
        M2 --> M3["regional_flow (162)"]
        M3 --> M4["rotation_invariant (198)"]
    end

    MIX --> Bundles
    TRF --> Bundles
    Bundles --> OOF["Out-of-Fold Predictions (100 XGBoost rounds, seed 42)"]
    OOF --> EV["Event-Level Scoring (1:1 onset match, F1 & delay)"]
    OOF --> SHAP["Exact TreeSHAP (pred_contribs per class)"]
    EV --> BOOT["Group-Clustered Paired Bootstrap (4,000 resamples)"]
```

## Installation

Run commands from the repository root using Python 3.12 on Linux x86-64. To enable GPU acceleration, replace the CPU PyTorch packages with a CUDA-compatible build and pass `--device 0` when running the detector.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m fallflow --help
```

## Running on a Sample Video

The full distribution includes YOLO11n weights in a sibling directory (`../03 - Models/yolo11n.pt`). If you only have this repository, download [yolo11n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) and pass its path to `--weights`.

```bash
python -m fallflow infer data/videos/fall-11.avi --model models/global_flow --weights "../03 - Models/yolo11n.pt" --urfd --out runs/front
```

Inspect `runs/front/preview.mp4` and `runs/front/events.jsonl`. You can replace the input video path with `0` for a webcam or an RTSP URL, and add `--show` when a display is available. The CLI defaults to `rotation_invariant` if `--model` is omitted. Only enable `--coffee-mask` for 320×240 `Coffee_room` recordings. Run `python -m fallflow --help` to see options for custom manifests.

## Testing and Reproduction

The two bundled sample clips and precomputed feature matrix (`data/inputs/windows.csv.gz`) are sufficient to run the commands below. The full test suite retrains models inside a temporary directory. For a quick check, run `python -m unittest -v tests.test_study.PipelineTests tests.test_study.RotationTests`.

```bash
python -m unittest -v
python -m study.train --transfer
python -m study.report
python -m study.threshold_audit
```

Open `runs/study/dashboard.html` in a JavaScript-enabled browser. Dashboard generation requires outputs from `--transfer`. If you pass a custom `--out` directory to `study.train`, pass the same path via `--results` to `study.report`. Threshold audit outputs are written to `runs/threshold_audit/events.csv`.

The packaged models in `models/` were refit on the full dataset, whereas the study dashboard and reported metrics use out-of-fold predictions. Note also that the CLI evaluates every active track ID, while the study selects one primary actor per frame.

## Optional: Full Pipeline from Raw RGB Videos

Read the [Sources and Licensing Terms](#sources-and-licensing-terms) section before downloading raw videos. You may also place reconstructed `.avi` files from the original archives into `data/videos/` matching the filenames and SHA-256 checksums listed in `data/inputs/videos.csv`. The download script fetches only missing clips and verifies SHA-256 digests. Run the sequence below to re-extract features across all 72 clips; `study.assemble` regenerates the `windows.csv.gz`, `segments.csv`, and `coverage.csv` files in `data/inputs/`.

```bash
python -m study.download --accept-research-terms
python -m study.cache --weights "../03 - Models/yolo11n.pt"
python -m study.extract --force
python -m study.assemble
python -m study.train --transfer
python -m study.report
```

`study.cache` skips any clip that already has a matching detection JSON in `data/detections/`. To render comparison demos after training, install FFmpeg and run:

```bash
python -m demos.replay
python -m demos.track
python -m demos.movie
```

For demo rendering alone, in addition to the two bundled clips (`fall-11`, `fall-11-cam1`), you need `fall-12`, `fall-12-cam1`, `le-C1`, `le-H38`, and `le-C63`. Only load `.pk` files that you generated yourself.

## English Demo Videos

After running `python -m study.train --transfer`, you can use FFmpeg (with Lato and DejaVu Sans Mono fonts installed) to render four 30-second feature clips plus a 12-chapter compilation. Videos play at 0.5× speed without audio and display ground-truth labels, out-of-fold predictions, and alerts for all four models.

```bash
python -m demos.english --videos data/videos --out runs/english
```

Point `--videos` to the directory containing the reconstructed `.avi` files. This requires 12 Le2i clips prefixed with `le-`: `C1`, `H38`, `C63`, `C10`, `H13`, `C14`, `H40`, `C41`, `H42`, `C69`, `H20`, and `H18`. To render a single video, pass `--film` with one of `Overview`, `Falls`, `Daily-Activities`, or `Difficult-Cases`. On-screen commentary reflects the reference study results.

## Scope and Limitations

This repository is a research proof-of-concept and is **not** suitable as a standalone safety or medical alarm system. It detects active falls and the immediate post-fall phase; pre-impact prediction has not been evaluated. Although the `rotation_invariant` model adds planar rotation/scale/translation-invariant point-cloud features, the overall system remains sensitive to camera viewpoint, perspective distortion, and occlusion.

## Dataset

The study combines **72 RGB clips** (16,664 frames, ~10.5 minutes total) from two public fall-detection benchmarks—**UR Fall Detection (URFD)** and **Le2i / ImViA** (annotated via **OmniFall**)—spanning three camera viewpoints and **28 distinct fall events** (12 of which are recorded simultaneously from front and overhead cameras, giving 40 labeled fall segments in total).

### Composition by Camera View

| View | Source | Clips (Fall / Non-Fall) | Groups | FPS | Frames | Duration (min–max) | Segments | Causal Windows |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `front` | URFD (`cam0`, horizontal) | 28 (12 / 16) | 28 | 30.0 | 5,079 | 169.3 s (3.0–10.0 s) | 67 | 1,450 |
| `oblique` | Le2i / ImViA (4 rooms) | 32 (16 / 16) | 8 subjects | 24.0 / 25.0 | 9,950 | 404.6 s (5.3–51.3 s) | 81 | 3,524 |
| `overhead` | URFD (`cam1`, ceiling) | 12 (12 / 0) | 12 (paired) | 30.0 | 1,635 | 54.5 s (3.0–7.2 s) | 24 | 379 |
| **Total** | **URFD + Le2i** | **72 (40 / 32)** | **36 unique** | **24–30** | **16,664** | **628.4 s** | **172** | **5,353** |

- **URFD (`front` & `overhead`)**: 28 horizontal front-view clips (12 falls, 16 ADLs) and 12 overhead ceiling-view clips corresponding to the same 12 fall events (`fall-01` through `fall-12`). Paired front and overhead recordings share the same group ID so they always stay in the same cross-validation fold. URFD does not provide subject-identity splits.
- **Le2i / ImViA (`oblique`)**: 32 selected fixed-camera oblique clips across four scenes and 8 OmniFall subject IDs:
  - `Coffee_room_01`: 7 clips (7 fall, 0 non-fall)
  - `Coffee_room_02`: 7 clips (1 fall, 6 non-fall)
  - `Home_01`: 5 clips (5 fall, 0 non-fall)
  - `Home_02`: 13 clips (3 fall, 10 non-fall)
  - Camera mounting angles are uncalibrated; this subset is not representative of the entire Le2i dataset.

### Class Taxonomy and Window Distribution

All clips are segmented into five action classes (`normal`, `fall`, `sit`, `bend`, `lie`), yielding **172 labeled segments** and **5,353 causal feature windows** sampled at ~10 Hz:

| View | `normal` | `fall` | `sit` | `bend` | `lie` | Total Windows |
|---|---:|---:|---:|---:|---:|---:|
| `front` | 677 | 292 | 155 | 247 | 79 | 1,450 |
| `oblique` | 2,469 | 451 | 535 | 69 | 0 | 3,524 |
| `overhead` | 76 | 264 | 39 | 0 | 0 | 379 |
| **Total** | **3,222** | **1,007** | **729** | **316** | **79** | **5,353** |

### Annotations and Label Provenance

- **URFD front (`data/inputs/urfd.csv`)**: Manually annotated action intervals (67 segments). The legacy `split` column in `urfd.csv` is unused in this 4-fold study.
- **URFD overhead**: Inherits approximate start/end timestamps from the paired front-view recordings (24 segments, marked `paired approximate`). Because the two URFD cameras are not frame-accurately synchronized, onset timing is approximate.
- **Le2i via OmniFall (`data/inputs/le2i_omnifall.csv`)**: Action codes 1 and 2 are merged into `fall`, 3 and 4 into `sit`, and 5 and 6 into `lie`; other activities and unlabeled gaps are assigned to `normal` (`background`).
- **Manual bending supplements (`data/inputs/bend.csv`)**: Four visually verified bending intervals added for Le2i clips `le-C10` (frames 92–138), `le-C41` (31–61), `le-C63` (486–548), and `le-H20` (95–131) using 0-based half-open `[first, stop)` frame indices and each file's actual FPS. Mild or brief bending motions may still be unlabeled.

### Repository Data Files

| Path | Description |
|---|---|
| `data/videos/` | Two bundled URFD sample clips: `fall-11.avi` (front, 130 frames) and `fall-11-cam1.avi` (overhead, 130 frames) |
| `data/detections/` | 72 precomputed YOLO11n person-detection JSON files (one per clip) |
| `data/inputs/videos.csv` | Master catalog of all 72 clips: view, group, fold, scene, frame count, FPS, download URL, and SHA-256 digest |
| `data/inputs/segments.csv` | Assembled ground-truth timeline of all 172 labeled intervals with label origin |
| `data/inputs/coverage.csv` | Per-segment count of extracted feature windows (tracks missing-detection coverage such as `le-H18`) |
| `data/inputs/windows.csv.gz` | Precomputed feature matrix (5,353 rows × 228 columns) used for training and evaluation |
| `data/inputs/urfd.csv` | Manual segment annotations for URFD clips |
| `data/inputs/le2i_omnifall.csv` | Raw OmniFall timestamps and subject IDs for the 32 Le2i clips |
| `data/inputs/bend.csv` | Four manually reviewed Le2i bending intervals |

### Pipeline, Splitting, and Leakage Prevention

- **Tracking & sampling**: YOLO11n (`imgsz=416`, stride 3) + ByteTrack + forward–backward Lucas–Kanade optical flow on Shi–Tomasi corners. Short tracker bridges fill brief detector misses. Each track emits causal feature windows at ~10 Hz. When multiple tracks exist on the same frame during study assembly, the track maximizing `conf − 0.5 × age` is chosen. Spurious tracks and ID switches can still introduce errors.
- **Room-specific filter**: `Coffee_room` clips use `fallflow/filter_coffee.py` to suppress repeated false-positive person boxes on a chair on the left side of the room. This rule was derived from inspecting the known scene and is applied uniformly across all four models; it is disabled on all other rooms. The system has not been blind-tested on unseen rooms.
- **Grouped 4-fold evaluation**: All models share the same deterministic 4-fold schedule. Each fold holds out 7 front clips, 8 oblique clips, and 3 overhead clips (18 clips per fold). Paired URFD front/overhead clips stay in the same fold, and every Le2i subject ID appears in only one fold. Each iteration trains on 3 folds and predicts only on the held-out fold. Mixed-view models pool all views during training and report metrics separately per view; the `--transfer` experiment keeps the same folds but trains solely on URFD front clips.
- **Training & alerting protocol**: Every configuration uses 100 XGBoost boosting rounds, random seed 42, and a fixed alert threshold of 0.50, with sample weights equal to the inverse square root of `(windows in segment × segments in class)`. An alarm triggers when the current fall probability reaches 0.50 and at least 2 of the last 3 samples meet the threshold, resetting after gaps > 450 ms. Each alert matches at most one labeled fall and must start within the labeled fall interval (an early alert causes both an FP and an FN). Median detection delay is computed over true positives only. Events are scored per video without counting paired URFD views as independent fall incidents.

### Overhead View Limitations

The overhead subset has **no independent negative (ADL-only) clips**. Only 76 tracked `normal` windows appear before falls across 4 clips, and `global_flow`, `regional_flow`, and `rotation_invariant` misclassify all 76 as `fall`. The 39 `sit` windows mainly capture initial seated postures, and there are no `bend` or `lie` labels. Accordingly, metrics are reported only for label pairs with data, and false-alarm rates per hour cannot be extrapolated. Because overhead timestamps are approximated from the front camera, shifting label onsets earlier or later by 200 ms shifts `rotation_invariant`'s overhead F1 from 0.593 to 0.741 or 0.519, respectively. Evaluating overhead deployment requires dedicated ADL recordings, independent timestamps, new subjects, and additional cameras.

## Key Results

Results below summarize out-of-fold event F1 across 72 clips (5,353 causal windows, 28 distinct falls) pooled by camera view across 4 folds. See `docs/results/metrics.csv` for TP/FP/FN counts, precision, recall, and median latency.

| Model | Features | Front · URFD | Oblique · Le2i | Overhead · URFD |
|---|---:|---:|---:|---:|
| `geometry` · Bounding-box geometry | 50 | **0.800** | 0.605 | 0.519 |
| `global_flow` · + Whole-person optical flow | 126 | 0.688 | **0.769** | **0.643** |
| `regional_flow` · + 3-region optical flow | 162 | 0.667 | 0.698 | 0.519 |
| `rotation_invariant` · + Planar invariants | 198 | 0.688 | 0.732 | 0.593 |

- **Paired bootstrap comparison**: Relative to `regional_flow`, `rotation_invariant` changes event F1 by +0.021 (front), +0.034 (oblique), and +0.074 (overhead). However, 95% group-clustered paired bootstrap intervals (4,000 resamples on fixed predictions, without retraining) all include 0. With only 8 Le2i subjects and 12 overhead events, there is insufficient evidence to conclude that `rotation_invariant` outperforms `regional_flow` in general.
- **Le2i error breakdown**: Both `global_flow` and `rotation_invariant` detect 15/16 Le2i falls, with 8 and 10 false positives, respectively. `le-H18` loses tracking throughout the entire fall and is counted as a false negative despite having zero windows. At the argmax window level (before alarm confirmation), `global_flow` misclassifies 6/535 `sit` windows as `fall` versus 14/535 for `rotation_invariant`, while both misclassify 15/69 `bend` windows as `fall`.
- **Cross-view transfer**: When trained exclusively on URFD front clips, `rotation_invariant` drops to 0.375 event F1 on Le2i oblique and 0.519 on URFD overhead (compared with 0.732 and 0.593 under mixed-view training). Because dataset source, subjects, lighting, room layout, and viewpoint all vary simultaneously, the drop cannot be attributed solely to camera angle.

## `rotation_invariant` Features and TreeSHAP

For matched point pairs `p → q` over elapsed time `Δt`, define centered coordinates `x = p − mean(p)`, `y = q − mean(q)`, velocities `v = (q − p) / Δt`, centered velocities `u = v − mean(v)`, and root-mean-square radius `R = RMS(‖x‖)`. Fewer than 6 points or degenerate/coincident points return `NaN`. Implementation is in `fallflow/invariant.py`.

| Feature | Definition |
|---|---|
| `shape` | `(λ_max − λ_min) / (λ_max + λ_min)` from the eigenvalues of `yᵀy` |
| `dilation` | `sum(x · u) / sum(‖x‖²)` |
| `radial` | Median signed radial velocity divided by `R` (with denominator clamped near the centroid) |
| `twist` | `|sum(x ×₂D u)| / sum(‖x‖²)` |
| `scatter` | Relative rate of change of the RMS radius |
| `disorder` | `1 − ‖mean(unit velocity vectors of moving points)‖` |
| `drift` | Centroid speed divided by `R` |
| `deform` | RMS velocity after subtracting rigid/bulk motion, divided by `R` |

For each of the 8 quantities, the mean and max are aggregated over 0.5 s and 2.0 s windows, plus `shape` change and motion `settling` (comparing the final 200 ms against the preceding peak) per window, totaling 36 features. Invariance is verified on identical matched point sets under planar rotation, translation, and uniform scaling; under real perspective shifts, detector boxes, tracked keypoints, and occlusions still vary. `rotation_invariant` retains all features from the three preceding models; this ablation compares input feature sets rather than runtime speed.

Exact TreeSHAP attributions (`pred_contribs`) are computed per class on held-out folds (contributions plus bias reconstruct raw margins). For pairwise action comparisons, logit SHAP differences are averaged by absolute value within each clip and then balanced across the two classes (reported only when sufficient labels exist). SHAP reflects model reliance on features, not causal relationships.

- `runs/study/shap.csv` stores feature rankings and mean signs; `runs/study/local.csv` stores the top 6 features, bias, and full margin per sample. Each `runs/study/<model>/oof_shap.npz` has axes `(sample, class, feature)` with the bias in the last column, joinable with `runs/study/scores.csv` on `model` and `sample`.
- `runs/study/events.csv`, `confusion.csv`, `metrics.csv`, `uncertainty.csv`, and `transfer.csv` support per-alert auditing. `runs/study/features.csv` maps feature groups (`excluded` columns are not passed to XGBoost).
- In `rotation_invariant`, `energy_peak_2000` and `iso_drift_max_2000` rank highest for `fall` vs. `sit` across all three views. For `fall` vs. `bend`, `iso_deform_max_2000` ranks 2nd on front view and 4th on Le2i oblique (note: only 4 Le2i bending segments exist, which is too few for firm conclusions).

## Sources and Licensing Terms

- **[UR Fall Detection Dataset](https://fenix.ur.edu.pl/mkepski/ds/uf.html)** — Michal Kępski and Bogdan Kwolek. Videos were transcoded, processed for feature extraction, annotated, and visualized. Derivative data and labels derived from URFD retain **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)** and are restricted to non-commercial academic research. Citation: B. Kwolek & M. Kępski, *Human fall detection on embedded platform using depth maps and wireless accelerometer*, Computer Methods and Programs in Biomedicine, 2014.
- **[Le2i / ImViA Fall Detection Dataset](https://search-data.ubfc.fr/imvia/FR-13002091000019-2024-04-09_Fall-Detection-Dataset.html)** ([Kaggle AVI mirror](https://www.kaggle.com/datasets/tuyenldvn/falldataset-imvia)) — I. Charfi et al., *Optimized spatio-temporal descriptors for real-time fall detection*, Journal of Electronic Imaging 22(4), 041106, 2013. Video rights remain with the original creators; the Kaggle mirror does not specify a license. Confirm terms with the rights holders before redistribution or commercial use.
- **[OmniFall](https://huggingface.co/datasets/simplexsigil2/omnifall)** — D. Schneider et al., [arXiv:2505.19889](https://arxiv.org/abs/2505.19889). Used to source Le2i action intervals, which were merged and supplemented as described above. OmniFall annotations are licensed under **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**.
- **YOLO11n and third-party libraries** are subject to their respective licenses; see the [Ultralytics license](https://www.ultralytics.com/license).

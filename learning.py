"""Manifest validation, labeling, fitting and event-level evaluation."""

import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

META = "video group split target track frame time area label event".split()


def manifest(path):
    a = pd.read_csv(path, dtype={"track": str, "group": str}, keep_default_na=False)
    required = "video group split track start end label".split()
    if set(required) - set(a) or a.empty:
        raise ValueError(f"Expected nonempty manifest with {required}")
    if a[required].eq("").any().any():
        raise ValueError("Empty annotation")
    if not set(a.split) <= set(["train", "val", "test"]):
        raise ValueError("Invalid split")
    if (
        (~np.isfinite(a[["start", "end"]])).any().any()
        or (a.start < 0).any()
        or (a.start >= a.end).any()
    ):
        raise ValueError("Invalid time interval")
    if not a.track.str.fullmatch(r"\*|[0-9]+").all():
        raise ValueError("Invalid track")
    a["path"] = a.video.map(lambda s: str((Path(path).resolve().parent / s).resolve()))
    for field in ["path", "group"]:
        if a.groupby(field).split.nunique().max() > 1:
            raise ValueError("Split leakage: " + field)
    if a.groupby("path").video.nunique().max() > 1:
        raise ValueError("Multiple aliases of same video")
    for _, v in a.groupby("path"):
        if "*" in set(v.track) and v.track.nunique() > 1:
            raise ValueError("Use either * or numeric track IDs per video")
        for _, s in v.groupby("track"):
            s = s.sort_values("start")
            if (s.start.to_numpy()[1:] < s.end.to_numpy()[:-1]).any():
                raise ValueError("Overlap in annotations")
    return a


def assemble(a, folder, out):
    """* is for single-person scenes only. Use the highest-confidence visible track per sample."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    audit = []
    for video, ann in a.groupby("video"):
        name = Path(video).stem
        try:
            d = pd.read_csv(Path(folder) / name / "windows.csv")
        except pd.errors.EmptyDataError:
            d = pd.DataFrame(columns=["time", "track", "conf", "age"])
        if len(d) and ann.track.iloc[0] == "*":
            rank = d["conf"] - d["age"] * 0.5
            d = d.loc[rank.groupby(d.time.round(5)).idxmax()]
        for event, r in ann.iterrows():
            take = (d.time >= r.start - 1e-6) & (d.time < r.end - 1e-6)
            if r.track != "*":
                take &= d.track == int(r.track)
            sub = d[take].copy()
            audit.append(dict(video=video, segment=event, label=r.label, windows=len(sub)))
            if not len(sub):
                continue
            sub = sub.assign(
                video=video,
                group=r.group,
                split=r.split,
                target=r.track,
                label=r.label,
                event=event,
            )
            rows.append(sub)
    if not rows:
        raise ValueError("No labeled tracks. Check IDs, video paths and seconds.")
    table = pd.concat(rows, ignore_index=True)
    table = table[META + [c for c in table if c not in META]]
    table.to_csv(out / "samples.csv", index=False, float_format="%.8g")
    a.drop(columns="path").to_csv(out / "segments.csv", index=False)
    pd.DataFrame(audit).to_csv(out / "coverage.csv", index=False)
    print(pd.crosstab(table.split, table.label))
    print("Segments with no samples:", sum(not s["windows"] for s in audit))


class Alarm:
    """Two positive samples in the last three. Hold until scores remain low."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.last = -10.0
        self.recent = deque(maxlen=3)
        self.active = False
        self.hit = -10.0

    def step(self, t, score):
        if t - self.last > 0.45:
            self.active = False
            self.recent.clear()
        self.last = t
        self.recent.append(score >= self.threshold)
        onset = False
        if score >= self.threshold:
            self.hit = t
            if not self.active and sum(self.recent) >= 2:
                onset = True
                self.active = True
        elif t - self.hit > 0.8:
            self.active = False
        return (
            "ALERT" if self.active else "WATCH" if score >= self.threshold else "MONITOR"
        ), onset


def evaluate_events(rows, segments, threshold):
    # One-to-one per target. Gaps and missing tracks leave events unmatched.
    events = []
    for (video, target), g in segments.groupby(["video", "track"]):
        sub = rows[(rows.video == video) & (rows.target == target)].sort_values("time")
        truth = g[g.label == "fall"].sort_values("start")
        matched = set()
        for tid, part in sub.groupby("track"):
            alarm = Alarm(threshold)
            for s in part.itertuples():
                if not alarm.step(s.time, s.score)[1]:
                    continue
                candidate = truth[(truth.start <= s.time + 1e-6) & (truth.end > s.time + 1e-6)]
                eid = candidate.index[0] if len(candidate) else None
                if eid is not None and eid not in matched:
                    status = "TP"
                    delay = round(s.time - truth.loc[eid, "start"], 3)
                    matched.add(eid)
                else:
                    status, delay = "FP", None
                events.append(
                    dict(
                        video=video,
                        track=tid,
                        at_s=s.time,
                        result=status,
                        label=s.label,
                        delay_s=delay,
                    )
                )
        for eid, row in truth.iterrows():
            if eid not in matched:
                events.append(
                    dict(
                        video=video,
                        track=target,
                        at_s=row.start,
                        result="FN",
                        label="fall",
                        delay_s=None,
                    )
                )
    counts = {c: sum(e["result"] == c for e in events) for c in ["TP", "FP", "FN"]}
    tp = counts["TP"]
    counts["f1"] = 2 * tp / max(1, 2 * tp + counts["FP"] + counts["FN"])
    return counts, events


def train(folder, out, features=None, seed=42):
    from sklearn.metrics import classification_report, confusion_matrix
    from xgboost import XGBClassifier

    folder, out = Path(folder), Path(out)
    out.mkdir(exist_ok=True, parents=True)
    seg = manifest(folder / "segments.csv")
    d = pd.read_csv(folder / "samples.csv", dtype={"target": str, "group": str})
    if (
        d.groupby("group").split.nunique().max() != 1
        or d.groupby("video").split.nunique().max() != 1
    ):
        raise ValueError("Leakage in samples")
    tr, va, te = [d[d.split == s].copy() for s in ["train", "val", "test"]]
    if any(z.empty for z in [tr, va, te]):
        raise ValueError("Need train, val and test samples")
    names = sorted(tr.label.unique().tolist())
    if len(names) < 2 or "fall" not in names or set(seg.label) - set(names):
        raise ValueError("Need fall and all classes represented in training")
    cols = [c for c in d if c not in META and tr[c].notna().any()]

    if features is not None:
        cols = [k for k in cols if k in features]

    def y(z):
        return z.label.map(names.index).to_numpy()

    # Square-root class and interval balancing, to reduce domination by long clips.
    weights = 1 / np.sqrt(
        tr.groupby("event").label.transform("size") * tr.groupby("label").event.transform("nunique")
    )
    weights = weights / weights.mean()
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(names),
        n_estimators=400,
        max_depth=4,
        min_child_weight=3,
        learning_rate=0.055,
        reg_lambda=3,
        colsample_bytree=0.75,
        subsample=0.85,
        tree_method="hist",
        n_jobs=2,
        random_state=seed,
        eval_metric="mlogloss",
        early_stopping_rounds=28,
    )
    model.fit(
        tr[cols],
        y(tr),
        sample_weight=weights.to_numpy(),
        eval_set=[(va[cols], y(va))],
        verbose=False,
    )
    model.save_model(out / "model.json")
    pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False).to_csv(
        out / "importance.csv", header=["importance"]
    )
    reports = {}
    for s, z in [("val", va), ("test", te)]:
        probs = model.predict_proba(z[cols])
        z["score"] = probs[:, names.index("fall")]
        pred = np.array(names)[probs.argmax(axis=1)]
        actual = seg[seg.split == s]
        if s == "val":
            trials = []
            for threshold in (0.30, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                ev, _ = evaluate_events(z, actual, threshold)
                trials.append({"threshold": threshold, **ev})
            pd.DataFrame(trials).to_csv(out / "thresholds.csv", index=False)
            threshold = max(trials, key=lambda m: (m["f1"], -m["FP"], -abs(m["threshold"] - 0.5)))[
                "threshold"
            ]
        ev, events = evaluate_events(z, actual, threshold)
        pd.DataFrame(events, columns="video track at_s result label delay_s".split()).to_csv(
            out / f"{s}_events.csv", index=False
        )
        pd.DataFrame(
            confusion_matrix(z.label, pred, labels=names), index=names, columns=names
        ).to_csv(out / f"{s}_confusion.csv")
        reports[s] = dict(
            events=ev,
            windows=classification_report(
                z.label, pred, labels=names, output_dict=True, zero_division=0
            ),
        )
        z[META].assign(
            prediction=pred, **{"p_" + n: probs[:, i] for i, n in enumerate(names)}
        ).to_csv(out / f"{s}_scores.csv", index=False)
        print(s, ev, "window accuracy", round(np.mean(pred == z.label), 3))
    info = dict(
        labels=names,
        features=cols,
        threshold=threshold,
        best_iteration=model.best_iteration,
        **json.loads((folder / "settings.json").read_text()),
    )
    (out / "meta.json").write_text(json.dumps(info, indent=2))
    (out / "metrics.json").write_text(json.dumps(reports, indent=2))
    print(
        "Selected threshold", threshold, "Features", len(cols), "Rounds", model.best_iteration + 1
    )


class Predictor:
    def __init__(self, path):
        from xgboost import XGBClassifier

        self.meta = json.loads((Path(path) / "meta.json").read_text())
        self.model = XGBClassifier(n_jobs=1)
        self.model.load_model(Path(path) / "model.json")
        self.model.set_params(n_jobs=1)
        if self.model.get_booster().feature_names != self.meta["features"]:
            raise ValueError("Incompatible model / feature schema")

    def predict(self, features):
        x = np.array([[features[k] for k in self.meta["features"]]], dtype=np.float32)
        scores = self.model.predict_proba(x, validate_features=False)[0]
        return dict(zip(self.meta["labels"], map(float, scores)))

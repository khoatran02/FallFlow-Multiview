"""Exploratory nested threshold selection for global_flow. Run from the project root."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fallflow.learning import evaluate_events
from study.train import CUT, KEYS, NAMES, VIEWS, fit, load


def predict(train, test, cols):
    model = fit(train, cols)
    scores = model.predict_proba(test[cols])[:, NAMES.index("fall")]
    return test[KEYS].assign(score=scores)


def select_threshold(train, truth, cols):
    # A single remaining lie group must stay in training for five-class fitting.
    lie = train.loc[train.label == "lie", "group"].unique()
    fixed = lie if len(lie) == 1 else []
    parts = []
    for fold in sorted(train.fold.unique()):
        val = (train.fold == fold) & ~train.group.isin(fixed)
        assert set(train.loc[val, "group"]).isdisjoint(train.loc[~val, "group"])
        parts.append(predict(train[~val], train[val], cols))
    inner = pd.concat(parts)
    truth = truth[~truth.group.isin(fixed)]
    views = [(inner[inner["view"] == v], truth[truth["view"] == v]) for v in VIEWS]

    def mean_f1(cut):
        return np.mean([evaluate_events(rows, labels, cut)[0]["f1"] for rows, labels in views])

    return max((i / 100 for i in range(10, 96, 5)), key=mean_f1)


def main():
    windows, segments = load()
    cols = json.loads(Path("models/global_flow/meta.json").read_text())["features"]
    events = []
    for fold in sorted(segments.fold.unique()):
        train, test = windows[windows.fold != fold], windows[windows.fold == fold]
        truth = segments[segments.fold == fold]
        assert set(train.group).isdisjoint(truth.group)
        chosen = select_threshold(train, segments[segments.fold != fold], cols)
        print(f"Fold {fold} selected {chosen:.2f}", flush=True)
        scores = predict(train, test, cols)
        for view in VIEWS:
            for method, cut in [("base", CUT), ("nested", chosen)]:
                _, rows = evaluate_events(
                    scores[scores["view"] == view], truth[truth["view"] == view], cut
                )
                events.extend(
                    dict(**r, view=view, cut=cut, method=method, held=fold) for r in rows
                )
    frame = pd.DataFrame(events)
    dest = Path("runs/threshold_audit")
    dest.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dest / "events.csv", index=False)
    counts = pd.crosstab([frame.method, frame["view"]], frame.result)
    counts["f1"] = 2 * counts.TP / (2 * counts.TP + counts.FP + counts.FN)
    counts["median_s"] = frame.groupby(["method", "view"]).delay_s.median()
    print(counts)


if __name__ == "__main__":
    main()

"""Out-of-fold multiclass classification with paired camera exclusions and exact TreeSHAP."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score

from fallflow.box_features import MODELS, family
from fallflow.learning import META, evaluate_events

KEYS = [x for x in META if x != "split"] + ["view", "fold"]
NAMES = ["bend", "fall", "lie", "normal", "sit"]
PAIRS = [("fall", "sit"), ("fall", "bend"), ("sit", "bend"), ("fall", "normal")]
VIEWS = ["front", "oblique", "overhead"]
ROUNDS = 100
CUT = 0.5


def load(root=Path("data/inputs")):
    d = pd.read_csv(root / "windows.csv.gz")
    seg = pd.read_csv(root / "segments.csv")
    assert (seg.groupby("group").fold.nunique() == 1).all()
    assert not d.duplicated(["video", "frame"]).any()
    assert (d.groupby("video").fold.nunique() == 1).all()
    assert set(d.video) <= set(seg.video)
    assert all(
        d[k].tolist() == seg.loc[d.event, k].tolist()
        for k in ["fold", "video", "view", "label", "group"]
    )
    return d, seg


def fit(d, cols):
    assert set(d.label) == set(NAMES)
    y = d.label.map(NAMES.index)
    weights = 1 / np.sqrt(
        d.groupby("event").label.transform("size") * d.groupby("label").event.transform("nunique")
    )
    m = xgb.XGBClassifier(
        n_estimators=ROUNDS,
        objective="multi:softprob",
        num_class=len(NAMES),
        max_depth=4,
        min_child_weight=3,
        learning_rate=0.07,
        reg_lambda=3,
        colsample_bytree=0.8,
        subsample=0.85,
        tree_method="hist",
        n_jobs=2,
        random_state=42,
        eval_metric="mlogloss",
    )
    m.fit(d[cols], y, sample_weight=weights / weights.mean())
    return m


def crossfit(d, cols, front_only=False):
    scores = np.full((len(d), len(NAMES)), np.nan)
    phi = (
        None
        if front_only
        else np.full((len(d), len(NAMES), len(cols) + 1), np.nan, dtype=np.float32)
    )
    errors = []
    for fold in range(4):
        held = d.fold == fold
        tr = d[~held]
        if front_only:
            tr = tr[tr["view"] == "front"]
        assert not set(d.loc[held, "group"]) & set(tr.group)
        booster = fit(tr, cols).get_booster()
        x = xgb.DMatrix(d.loc[held, cols], nthread=2)
        scores[held] = booster.predict(x)
        if phi is None:
            continue
        margins = booster.predict(x, output_margin=True)
        z = booster.predict(x, pred_contribs=True, strict_shape=True, approx_contribs=False)
        errors.append(float(np.abs(z.sum(2) - margins).max()))
        np.testing.assert_allclose(z.sum(2), margins, rtol=4e-5, atol=5e-5)
        phi[held] = z
    assert np.isfinite(scores).all()
    z = (
        d[KEYS]
        .copy()
        .assign(score=scores[:, NAMES.index("fall")], prediction=np.array(NAMES)[scores.argmax(1)])
    )
    for j, name in enumerate(NAMES):
        z["p_" + name] = scores[:, j]
    return z, phi, max(errors, default=None)


def explain(d, phi, cols):
    ranks = []
    local = []
    for view in VIEWS:
        part = d[d["view"] == view]
        for left, right in [("fall", None)] + PAIRS:
            pair = left if right is None else left + "-" + right
            g = part if right is None else part[part.label.isin([left, right])]
            if right and set(g.label) != {left, right}:
                continue
            z = phi[:, NAMES.index(left)].copy()
            if right:
                z -= phi[:, NAMES.index(right)]
            m = pd.DataFrame(z[g.index, :-1], columns=cols)

            # Absolute SHAP averaged inside each video, then over videos. Equal class weights for pairs.
            def balance(a, absolute):
                b = m.abs() if absolute else m
                return b[a].groupby(g.video.to_numpy()[a]).mean().mean()

            a = (g.label == left).to_numpy()
            importance = (
                (balance(a, True) + balance(~a, True)) * 0.5
                if right
                else m.abs().groupby(g.video.to_numpy()).mean().mean()
            )
            r = pd.DataFrame(
                dict(
                    feature=cols,
                    family=[family(k) for k in cols],
                    mean_abs=importance.to_numpy(),
                    mean_left=balance(a, False).to_numpy(),
                    mean_right=balance(~a, False).to_numpy(),
                    missing=d.loc[g.index, cols].isna().mean().to_numpy(),
                )
            )
            r["contrast"] = r.mean_left - r.mean_right
            ranks.append(r.sort_values("mean_abs", ascending=False).assign(view=view, pair=pair))
            # Top signed effects per sample, including negative controls from other classes.
            for i in part.index:
                idx = np.argsort(-np.abs(z[i, :-1]))[:6]
                local.append(
                    (
                        view,
                        pair,
                        i,
                        float(z[i, -1]),
                        float(z[i].sum()),
                        json.dumps([[cols[j], round(float(z[i, j]), 5)] for j in idx]),
                    )
                )
    return pd.concat(ranks, ignore_index=True), pd.DataFrame(
        local, columns=["view", "pair", "sample", "bias", "margin", "effects"]
    )


def metrics(z, seg):
    summary = []
    eve = []
    conf = []
    for view in VIEWS:
        sub = z[z["view"] == view]
        truth = seg[seg["view"] == view]
        count, events = evaluate_events(sub, truth, CUT)
        tp, fp, fn = [count[k] for k in ("TP", "FP", "FN")]
        delays = [x["delay_s"] for x in events if x["result"] == "TP"]
        labels = sorted(truth.label.unique())
        extra = {}
        for sign in (-1, 1):
            shifted = truth.copy()
            mask = shifted.label == "fall"
            shifted.loc[mask, "start"] = (shifted.loc[mask, "start"] + 0.2 * sign).clip(lower=0)
            extra["f1_early" if sign < 0 else "f1_late"] = evaluate_events(sub, shifted, CUT)[0][
                "f1"
            ]
        missed = sum(not (sub.event == i).any() for i in truth.index[truth.label == "fall"])
        summary.append(
            dict(
                view=view,
                clips=truth.video.nunique(),
                negative_clips=truth.video.nunique() - truth[truth.label == "fall"].video.nunique(),
                windows=len(sub),
                empty_falls=missed,
                **count,
                precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn),
                median_s=np.median(delays) if delays else np.nan,
                macro=f1_score(
                    sub.label, sub.prediction, labels=labels, average="macro", zero_division=0
                ),
                **extra,
            )
        )
        eve.extend(dict(view=view, **r) for r in events)
        cm = pd.crosstab(sub.label, sub.prediction).reindex(
            index=NAMES, columns=NAMES, fill_value=0
        )
        conf.append(cm.reset_index().assign(view=view))
    return pd.DataFrame(summary), pd.DataFrame(eve), pd.concat(conf)


def paired_bootstrap(events, seg):
    # Conditional on the fitted folds. Compare the last two variants on identical groups.
    rng = np.random.default_rng(42)
    out = []
    for view in VIEWS:
        g = seg[seg["view"] == view].group.unique()
        ids = rng.integers(0, len(g), size=(4000, len(g)))
        pred = []
        for name in ("regional_flow", "rotation_invariant"):
            e = events[(events.model == name) & (events["view"] == view)]
            mapping = seg.drop_duplicates("video").set_index("video").group
            t = (
                pd.crosstab(e.video.map(mapping), e.result)
                .reindex(index=g, columns=["TP", "FP", "FN"], fill_value=0)
                .to_numpy()
            )
            tp, fp, fn = t[ids].sum(1).T
            den = 2 * tp + fp + fn
            pred.append(
                np.divide(2 * tp, den, out=np.full_like(den, np.nan, dtype=float), where=den > 0)
            )
        diff = pred[1] - pred[0]
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        out.append(
            dict(view=view, groups=len(g), valid=int(np.isfinite(diff).sum()), lower=lo, upper=hi)
        )
    return pd.DataFrame(out)


def run(out, transfer=False):
    d, seg = load()
    out.mkdir(exist_ok=True, parents=True)
    schemas = {k: family(k) for k in d if k not in KEYS}
    pd.Series(schemas, name="family").rename_axis("feature").to_csv(out / "features.csv")
    tables = {
        k: [] for k in ["metrics", "events", "confusion", "scores", "shap", "local", "transfer"]
    }
    for name, groups in MODELS.items():
        cols = [c for c, f in schemas.items() if f in groups]
        print(name, len(cols), flush=True)
        z, phi, err = crossfit(d, cols)
        folder = out / name
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / "oof_shap.npz", values=phi, features=cols, classes=NAMES)
        rankings, local = explain(z.join(d[cols]), phi, cols)
        summary, events, conf = metrics(z, seg)
        print(summary[["view", "TP", "FP", "FN", "f1"]].to_string(index=False), flush=True)
        for k, t in zip(
            ["metrics", "events", "confusion", "scores", "shap", "local"],
            [
                summary.assign(features=len(cols), error=err),
                events,
                conf,
                z.assign(sample=z.index),
                rankings,
                local,
            ],
        ):
            tables[k].append(t.assign(model=name))
        if transfer:
            zz, _, _ = crossfit(d, cols, True)
            tables["transfer"].append(metrics(zz, seg)[0].assign(model=name))
        # Refit solely for use on new videos. All reported metrics and SHAP come from held-out folds.
        fit(d, cols).save_model(folder / "model.json")
        meta = dict(
            features=cols,
            labels=NAMES,
            threshold=CUT,
            independent=True,
            imgsz=416,
            stride=3,
            weights="yolo11n.pt",
            rounds=ROUNDS,
            fit="all clips",
        )
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    for k, parts in tables.items():
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(
                out / (k + ".csv"), index=False, float_format="%.8g"
            )
    paired_bootstrap(pd.concat(tables["events"], ignore_index=True), seg).to_csv(
        out / "uncertainty.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/study"))
    parser.add_argument(
        "--transfer", action="store_true", help="Also train on URFD front views only"
    )
    args = parser.parse_args()
    run(args.out, args.transfer)

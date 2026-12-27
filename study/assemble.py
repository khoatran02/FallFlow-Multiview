"""Generate intervals and assemble shared features. No model scores enter labeling."""

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("data/inputs")


def intervals():
    catalog = pd.read_csv(BASE / "videos.csv")
    ur = pd.read_csv(BASE / "urfd.csv")
    le = pd.read_csv(BASE / "le2i_omnifall.csv")
    bends = pd.read_csv(BASE / "bend.csv")
    items = []
    for v in catalog.itertuples():
        end = v.frames / v.fps
        if v.view != "oblique":
            g = ur[ur.group == v.group].sort_values("start")
            spans = [
                (r.start, r.label, "URFD manual" if v.view == "front" else "paired approximate")
                for r in g.itertuples()
            ]
        else:
            # Treat unassigned gaps and unclassified ADLs as background.
            g = le[le["clip"] == v.clip].sort_values("start")
            actions = {1: "fall", 2: "fall", 3: "sit", 4: "sit", 5: "lie", 6: "lie"}
            spans = [(0.0, "normal", "background")]
            for r in g.itertuples():
                label = actions.get(r.label, "normal")
                spans.append((max(r.start, 0), label, "OmniFall"))
                if (
                    r.end < end - 0.08
                    and not ((g.start > r.start) & (g.start < r.end + 0.08)).any()
                ):
                    spans.append((r.end, "normal", "background"))
            for r in bends[bends["clip"] == v.clip].itertuples():
                a, b = r.first / v.fps, r.stop / v.fps
                assert not any(a < t < b and label == "fall" for t, label, _ in spans)
                spans = [s for s in spans if not a <= s[0] < b] + [
                    (a, "bend", "manual review"),
                    (b, "normal", "background"),
                ]
            spans = sorted(spans, key=lambda s: s[0])
        merged = []
        for t, label, src in spans:
            if t >= end:
                continue
            if merged and t == merged[-1][0]:
                merged.pop()
            if not merged or merged[-1][1] != label:
                merged.append((t, label, src))
        assert merged[0][0] == 0
        for (t, action, src), u in zip(merged, [z[0] for z in merged[1:]] + [end]):
            items.append(
                dict(
                    video=v.clip,
                    group=v.group,
                    view=v.view,
                    fold=v.fold,
                    track="*",
                    start=t,
                    end=u,
                    label=action,
                    origin=src,
                )
            )
    return pd.DataFrame(items)


def build():
    seg = intervals()
    rows = []
    audit = []
    for video, g in seg.groupby("video"):
        df = pd.read_csv(Path("runs/raw") / (video + ".csv"))
        # Single main actor per clip. At most one row per decoded frame.
        if len(df):
            rank = df.conf - 0.5 * df.age
            df = df.loc[rank.groupby(df.frame).idxmax()].sort_values("time")
        for event, r in g.iterrows():
            mask = (df.time >= r.start - 1e-6) & (df.time < r.end - 1e-6)
            audit.append(dict(video=video, event=event, windows=int(mask.sum()), label=r.label))
            if mask.any():
                rows.append(
                    df[mask].assign(
                        video=video,
                        group=r.group,
                        view=r["view"],
                        fold=r.fold,
                        target="*",
                        event=event,
                        label=r.label,
                    )
                )
    d = pd.concat(rows, ignore_index=True)
    assert not d.duplicated(["video", "frame"]).any()
    assert seg.groupby("group").fold.nunique().max() == 1
    assert np.isfinite(d.time).all()
    d.to_csv(BASE / "windows.csv.gz", index=False, float_format="%.9g")
    seg.to_csv(BASE / "segments.csv", index=False)
    pd.DataFrame(audit).to_csv(BASE / "coverage.csv", index=False)
    print(pd.crosstab(d["view"], d.label))
    print(pd.crosstab(seg["view"], seg.label))


if __name__ == "__main__":
    build()

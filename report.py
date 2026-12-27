"""Build a single-file offline dashboard for this study."""

import json
from pathlib import Path

import pandas as pd


def records(name):
    return json.loads(
        pd.read_csv("results/" + name + ".csv").to_json(orient="records", double_precision=5)
    )


def main():
    d = {n: records(n) for n in ["metrics", "uncertainty", "events", "transfer"]}
    shap = pd.read_csv("results/shap.csv")
    d["rank"] = json.loads(
        shap.groupby(["model", "view", "pair"])
        .head(10)
        .to_json(orient="records", double_precision=5)
    )
    d["iso"] = json.loads(
        shap[shap.family == "invariant"]
        .groupby(["view", "pair"])
        .head(6)
        .to_json(orient="records", double_precision=5)
    )
    scores = pd.read_csv("results/scores.csv")
    local = pd.read_csv("results/local.csv", usecols=["sample", "model", "pair", "effects"])
    loc = local[local.pair == "fall"].set_index(["model", "sample"]).effects
    clips = {}
    for r in scores.itertuples():
        v = clips.setdefault(r.video, dict(view=r.view, points={}))
        if r.model == "A":
            v["points"][r.sample] = [round(r.time, 3), r.label, r.track, [], []]
        pt = v["points"][r.sample]
        pt[3].append(round(r.score, 4))
        pt[4].append(json.loads(loc[r.model, r.sample])[:5])
    for value in clips.values():
        value["points"] = list(value["points"].values())
    d["clips"] = clips
    template = Path("dashboard.html").read_text()
    Path("FallFlow-Multiview.html").write_text(
        template.replace(
            "REPORT_DATA",
            json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
                "</", "<\\/"
            ),
        )
    )


if __name__ == "__main__":
    main()

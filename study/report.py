"""Build a single-file offline dashboard for this study."""

import argparse
import json
from pathlib import Path

import pandas as pd


def records(folder, name):
    return json.loads(
        pd.read_csv(folder / f"{name}.csv").to_json(orient="records", double_precision=5)
    )


def build(folder):
    d = {n: records(folder, n) for n in ["metrics", "uncertainty", "events", "transfer"]}
    shap = pd.read_csv(folder / "shap.csv")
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
    scores = pd.read_csv(folder / "scores.csv")
    local = pd.read_csv(folder / "local.csv", usecols=["sample", "model", "pair", "effects"])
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
    template = Path(__file__).with_name("dashboard.html").read_text()
    (folder / "dashboard.html").write_text(
        template.replace(
            "REPORT_DATA",
            json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
                "</", "<\\/"
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("runs/study"))
    folder = parser.parse_args().results
    if not (folder / "transfer.csv").is_file():
        parser.error(f"Run python -m study.train --transfer --out {folder} first")
    build(folder)

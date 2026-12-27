"""Run from package root with python -m unittest -v."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from study.assemble import intervals
from fallflow.box_features import family
from fallflow.invariant import Invariant, descriptors
from fallflow.learning import Predictor, evaluate_events
from study.report import build
from study.train import KEYS, MODELS, NAMES, load, run


class RotationTests(unittest.TestCase):
    def test_planar_similarity(self):
        rng = np.random.default_rng(8)
        p = rng.normal(0, 12, (32, 2))
        q = p + rng.normal(0, 1, (32, 2))
        original = descriptors(p, q, 0.04)
        for a in [0, 0.37, np.pi / 2, np.pi, -2.14]:
            c, s = np.cos(a), np.sin(a)
            rot = np.array([[c, -s], [s, c]])
            actual = descriptors(3 * p @ rot + 17, 3 * q @ rot + 17, 0.04)
            np.testing.assert_allclose(actual, original, atol=1e-10)

    def test_sparse_and_degenerate(self):
        for n in (0, 4, 10):
            a = np.zeros((n, 2))
            self.assertTrue(np.isnan(descriptors(a, a, 0.04)).all())

    def test_translation_and_expansion(self):
        p = np.random.default_rng(5).normal(size=(20, 2))
        x = descriptors(p, p + [1, 1], 0.05)
        np.testing.assert_allclose(x[[1, 2, 3, 4, 7]], 0, atol=1e-10)
        self.assertAlmostEqual(descriptors(p, p * 1.1, 0.05)[1], 2)

    def test_history(self):
        z = Invariant()
        for i in range(90):
            z.update(i / 30, 1 / 30, np.zeros((0, 2)), np.zeros((0, 2)))
        self.assertEqual(len(z.buffer), 60)
        self.assertEqual(len(z.vector()), 36)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.seg = load()

    def test_folds_and_actions(self):
        d = intervals()
        pd.testing.assert_frame_equal(d, self.seg)
        self.assertEqual(d.video.nunique(), 72)
        self.assertEqual(d.groupby("group").fold.nunique().max(), 1)
        self.assertEqual(d[d["view"] == "oblique"].group.nunique(), 8)
        self.assertEqual(len(d[d.label == "fall"]), 40)
        self.assertEqual(d[d.label == "fall"].video.nunique(), 40)
        self.assertNotIn("bend", set(d[d["view"] == "overhead"].label))

    def test_features_and_models(self):
        expected = {"geometry": 50, "global_flow": 126, "regional_flow": 162, "rotation_invariant": 198}
        self.assertEqual(set(MODELS), set(expected))
        previous = set()
        for name, groups in MODELS.items():
            cols = [c for c in self.x if c not in KEYS and family(c) in groups]
            self.assertTrue(previous < set(cols))
            previous = set(cols)
            self.assertEqual(len(cols), expected[name])
            model = Predictor(Path("models") / name)
            self.assertEqual(model.meta["features"], cols)
            self.assertAlmostEqual(sum(model.predict(self.x.iloc[15]).values()), 1, places=5)

    def test_live_features(self):
        import cv2

        from fallflow.pipeline import frames

        cv2.setNumThreads(1)
        k = "fall-11"
        cache = json.loads(Path("data/detections/" + k + ".json").read_text())
        checked = 0
        cols = json.loads(Path("models/rotation_invariant/meta.json").read_text())["features"]
        g = self.x[self.x.video == k].set_index("frame")
        for i, _, _, _, _, updates in frames("data/videos/" + k + ".avi", None, 3, cache, True):
            if i in g.index:
                a = updates[int(g.loc[i, "track"])]
                np.testing.assert_allclose(
                    [a[c] for c in cols], g.loc[i, cols].to_numpy(float), rtol=1e-5, atol=1e-5
                )
                checked += 1
        self.assertEqual(checked, len(g))


class ResultsTests(unittest.TestCase):
    """Rebuild the full study without requiring checked-in predictions or SHAP tensors."""

    @classmethod
    def setUpClass(cls):
        cls.out = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        run(cls.out, transfer=True)
        cls.x, cls.seg = load()
        cls.scores = pd.read_csv(cls.out / "scores.csv")
        cls.metrics = pd.read_csv("docs/results/metrics.csv")

    def test_reference_results(self):
        for name in ["metrics", "transfer", "uncertainty", "events", "shap"]:
            with self.subTest(table=name):
                pd.testing.assert_frame_equal(
                    pd.read_csv(self.out / f"{name}.csv"),
                    pd.read_csv(f"docs/results/{name}.csv"),
                    rtol=1e-5, atol=1e-6,
                )

    def test_dashboard(self):
        build(self.out)
        page = (self.out / "dashboard.html").read_text()
        self.assertNotIn("REPORT_DATA", page)
        self.assertEqual(json.loads(page.split("const D=", 1)[1].split(";\n", 1)[0])["models"], list(MODELS))
        self.assertTrue(all(video in page for video in self.seg.video.unique()))

    def test_shap_matches_predictions(self):
        for m in MODELS:
            z = self.scores[self.scores.model == m]
            self.assertListEqual(z.video.tolist(), self.x.video.tolist())
            self.assertListEqual(z.frame.tolist(), self.x.frame.tolist())
            with np.load(self.out / m / "oof_shap.npz") as f:
                values = f["values"]
                self.assertEqual(f["classes"].tolist(), NAMES)
                self.assertEqual(
                    f["features"].tolist(),
                    json.loads(Path(f"models/{m}/meta.json").read_text())["features"],
                )
                np.testing.assert_allclose(
                    softmax(values.sum(axis=2), axis=1), z[["p_" + s for s in NAMES]], atol=4e-6
                )

    def test_event_counts(self):
        for r in self.metrics.itertuples():
            s = self.scores[(self.scores["view"] == r.view) & (self.scores.model == r.model)]
            res, events = evaluate_events(s, self.seg[self.seg["view"] == r.view], 0.5)
            self.assertAlmostEqual(r.f1, res["f1"])
            self.assertEqual((r.TP, r.FP, r.FN), (res["TP"], res["FP"], res["FN"]))
            if r.view == "oblique":
                self.assertTrue(any(e["video"] == "le-H18" and e["result"] == "FN" for e in events))

    def test_no_unobserved_pairs(self):
        rank = pd.read_csv(self.out / "shap.csv")
        self.assertEqual(rank.groupby(["model", "view"]).ngroups, 12)
        self.assertTrue(rank[(rank["view"] == "overhead") & rank.pair.str.contains("bend")].empty)

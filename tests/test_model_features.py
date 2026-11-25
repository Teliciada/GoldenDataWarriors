import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import joblib


MODEL_PATH = Path(__file__).resolve().parents[1] / "MITx_2.98x_Model.py"
spec = importlib.util.spec_from_file_location("defensive_model", MODEL_PATH)
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)


def sample_possession():
    defenders = np.array([[80, 20], [78, 14], [79, 29], [72, 40], [70, 22]], dtype=float)
    offense = np.array([[78, 16], [70, 12], [74, 30], [67, 40], [64, 22]], dtype=float)
    return {
        "defense_xy": np.repeat(defenders[None, :, :], 3, axis=0),
        "offense_xy": np.repeat(offense[None, :, :], 3, axis=0),
        "ball_xyz": np.repeat(np.array([[78.0, 14.0, 4.0]]), 3, axis=0),
        "defender_ids": np.arange(10, 15),
        "offensive_ids": np.arange(20, 25),
        "time": np.array([0.0, 0.04, 0.08]),
    }


class ModelFeatureTests(unittest.TestCase):
    def test_distance_features_use_feet_and_preserve_original_inputs(self):
        possession = sample_possession()
        features = model.create_features(possession)
        self.assertEqual(features.shape, (3, 5, 5, 17))
        original = np.concatenate(
            (model.create_spatial_features(possession), model.create_temporal_features(possession)),
            axis=3,
        )
        np.testing.assert_allclose(features[..., :11], original)

        defender = possession["defense_xy"][0, 0]
        opponent = possession["offense_xy"][0, 0]
        hoop = model.infer_defended_hoop(possession["defense_xy"], possession["offense_xy"])
        ideal = model.predict_defender_location(opponent, possession["ball_xyz"][0, :2], hoop)
        self.assertAlmostEqual(features[0, 0, 0, 11], np.linalg.norm(defender - opponent))
        self.assertAlmostEqual(features[0, 0, 0, 12], np.linalg.norm(defender - ideal))

    def test_ideal_distance_uses_missing_ball_fallback(self):
        possession = sample_possession()
        possession["ball_xyz"][0] = np.nan
        features = model.create_features(possession)
        defender = possession["defense_xy"][0, 0]
        opponent = possession["offense_xy"][0, 0]
        hoop = model.infer_defended_hoop(possession["defense_xy"], possession["offense_xy"])
        ideal = model.predict_defender_location(opponent, None, hoop)
        self.assertAlmostEqual(features[0, 0, 0, 12], np.linalg.norm(defender - ideal))

    def test_both_proximity_rankings(self):
        possession = sample_possession()
        features = model.create_features(possession)
        defenders = possession["defense_xy"][0]
        offense = possession["offense_xy"][0]
        distances = np.linalg.norm(defenders[:, None, :] - offense[None, :, :], axis=2)
        for defender in range(5):
            for opponent in range(5):
                distance = distances[defender, opponent]
                expected_defender_rank = 1 + sum(distances[:, opponent] < distance)
                expected_offense_rank = 1 + sum(distances[defender, :] < distance)
                self.assertEqual(features[0, defender, opponent, 13], expected_defender_rank)
                self.assertEqual(features[0, defender, opponent, 14], expected_offense_rank)

    def test_equal_distances_share_a_rank(self):
        possession = sample_possession()
        possession["defense_xy"][:, 1] = possession["defense_xy"][:, 0]
        features = model.create_features(possession)
        self.assertEqual(features[0, 0, 0, 13], 1)
        self.assertEqual(features[0, 1, 0, 13], 1)
        self.assertEqual(features[0, 4, 0, 13], 3)

    def test_rankings_ignore_missing_distances(self):
        possession = sample_possession()
        spatial = model.create_spatial_features(possession)
        spatial[0, 0, 0, 0] = np.nan
        temporal = model.create_temporal_features(possession)
        with patch.object(model, "create_spatial_features", return_value=spatial):
            with patch.object(model, "create_temporal_features", return_value=temporal):
                features = model.create_features(possession)
        self.assertTrue(np.isnan(features[0, 0, 0, 13]))
        self.assertTrue(np.isnan(features[0, 0, 0, 14]))
        self.assertEqual(features[0, 4, 0, 13], 2)
        self.assertTrue(np.isnan(features[0, 0, 0, 15]))
        self.assertTrue(np.isnan(features[0, 0, 0, 16]))

    def test_crowding_flags_include_the_boundary_and_distinguish_radii(self):
        possession = sample_possession()
        possession["offense_xy"][:, 0] = [50, 25]
        possession["defense_xy"][:, 0] = [50, 25]
        possession["defense_xy"][:, 1] = [53, 29]
        features = model.create_features(possession)
        np.testing.assert_array_equal(features[:, :, 0, 15], np.ones((3, 5)))
        np.testing.assert_array_equal(features[:, :, 0, 16], np.zeros((3, 5)))

        possession["defense_xy"][:, 1] = [50, 26]
        features = model.create_features(possession)
        np.testing.assert_array_equal(features[:, :, 0, 15], np.ones((3, 5)))
        np.testing.assert_array_equal(features[:, :, 0, 16], np.ones((3, 5)))

        possession["defense_xy"][:, 1] = [50, 26.01]
        features = model.create_features(possession)
        np.testing.assert_array_equal(features[:, :, 0, 15], np.ones((3, 5)))
        np.testing.assert_array_equal(features[:, :, 0, 16], np.zeros((3, 5)))

        possession["defense_xy"][:, 1] = [50, 30.01]
        features = model.create_features(possession)
        np.testing.assert_array_equal(features[:, :, 0, 15], np.zeros((3, 5)))

    def test_crowding_flag_is_known_when_two_nearby_defenders_are_observed(self):
        possession = sample_possession()
        spatial = model.create_spatial_features(possession)
        spatial[0, 2, 0, 0] = np.nan
        temporal = model.create_temporal_features(possession)
        with patch.object(model, "create_spatial_features", return_value=spatial):
            with patch.object(model, "create_temporal_features", return_value=temporal):
                features = model.create_features(possession)
        self.assertEqual(features[0, 0, 0, 15], 1)
        self.assertTrue(np.isnan(features[0, 0, 0, 16]))

    def test_short_possessions(self):
        for frame_count in (1, 2):
            with self.subTest(frame_count=frame_count):
                possession = sample_possession()
                for key in ("defense_xy", "offense_xy", "ball_xyz", "time"):
                    possession[key] = possession[key][:frame_count]
                features = model.create_features(possession)
                self.assertEqual(features.shape, (frame_count, 5, 5, 17))
                self.assertTrue(np.isfinite(features).all())

    def test_public_prediction_accepts_earlier_model_feature_counts(self):
        possession = sample_possession()

        class LegacyModel:
            def __init__(self, n_features):
                self.n_features_in_ = n_features

            def predict_proba(self, X):
                if X.shape[1] != self.n_features_in_:
                    raise AssertionError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
                return np.tile([0.1, 0.9], (len(X), 1))

        for n_features in (11, 13, 15, 16):
            with self.subTest(n_features=n_features):
                with patch.object(model, "load_trained_model", return_value=LegacyModel(n_features)):
                    predictions = model.predict(possession)
                self.assertEqual(predictions.shape, (3, 5))
                np.testing.assert_array_equal(predictions, np.full((3, 5), 20))

    def test_new_pipeline_trains_and_predicts_with_added_features(self):
        possession = sample_possession()
        features = model.create_features(possession)
        X = features.reshape(-1, features.shape[-1])
        y = np.tile(np.eye(5, dtype=int).reshape(-1), len(features))
        for feature_count in (11, 13, 15, 16, 17):
            with self.subTest(feature_count=feature_count):
                estimator = model.create_mlp_pipeline()
                estimator.set_params(mlpclassifier__max_iter=40)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    estimator.fit(X[:, :feature_count], y)
                with tempfile.TemporaryDirectory() as directory:
                    saved_model = Path(directory) / "model.joblib"
                    joblib.dump(estimator, saved_model)
                    with patch.object(model, "MODEL_PATH", str(saved_model)):
                        model.load_trained_model.cache_clear()
                        predictions = model.predict(possession)
                        model.load_trained_model.cache_clear()
                self.assertEqual(predictions.shape, (3, 5))
                self.assertTrue(np.isin(predictions, possession["offensive_ids"]).all())


if __name__ == "__main__":
    unittest.main()

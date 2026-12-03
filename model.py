"""Submission adapter for defensive matchup prediction.

The public Model.__init__(submission_dir) and Model.predict(tracking)
signatures are intentionally stable.
"""
from pathlib import Path
import json

import joblib

from assignment_core import (
    predict_baseline_ideal_defender_location,
    predict_baseline_closest_offensive_player,
    predict_ml_model,
    combine_predictions,
)


class Model:
    """Load trained classifiers and predict defensive assignments."""

    def __init__(self, submission_dir):
        submission_dir = Path(submission_dir)
        self.config = json.loads((submission_dir / "config.json").read_text())

        mlp_path = submission_dir / "defensive_assignment_mlp.joblib"
        rf_path = submission_dir / "defensive_assignment_random_forest.joblib"

        if not mlp_path.is_file():
            raise FileNotFoundError(f"Trained MLP model not found: {mlp_path}")
        if not rf_path.is_file():
            raise FileNotFoundError(f"Trained Random Forest model not found: {rf_path}")

        self.mlp_model = joblib.load(mlp_path)
        self.rf_model = joblib.load(rf_path)

    def predict(self, tracking):
        """Return one offensive-player ID per defender and frame."""
        _, costs_ideal = predict_baseline_ideal_defender_location(tracking)
        _, costs_closest = predict_baseline_closest_offensive_player(tracking)
        _, costs_mlp = predict_ml_model(tracking, self.mlp_model)
        _, costs_rf = predict_ml_model(tracking, self.rf_model)

        return combine_predictions(
            [costs_ideal, costs_closest, costs_mlp, costs_rf],
            tracking["offensive_ids"],
        )

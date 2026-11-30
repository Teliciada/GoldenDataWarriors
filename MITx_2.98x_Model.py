import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib
import glob
import re

from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter

from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

from functools import lru_cache


# =============================================================
# SETTINGS
# =============================================================

skip_unknown_match_ups = True
hyperparameter_optimization = False
trim_possessions_to_fully_assigned = False

input_pattern = "event_{}_labeled.csv"

MODEL_PATH = os.path.join("models", "defensive_assignment_mlp.joblib")
RF_MODEL_PATH = os.path.join("models", "defensive_assignment_random_forest.joblib")

LEFT_HOOP = (5.25, 25.0)
RIGHT_HOOP = (88.75, 25.0)

COURT_SIZE_X = 94
COURT_SIZE_Y = 50


# Shared MLP settings for every cross-validation fold and final model.
MLP_PARAMETERS = {
    "hidden_layer_sizes": (12, 4),
    "activation": "relu",
    "solver": "adam",
    "alpha": 0.015,
    "learning_rate_init": 0.0005,
    "max_iter": 1000,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 20,
    "random_state": 17,
}

# Shared Random Forest settings for every cross-validation fold and final model.
RF_PARAMETERS = {
    "n_estimators": 300,
    "max_features": "sqrt",
    "min_samples_leaf": 2,
    "class_weight": "balanced_subsample",
    "n_jobs": -1,
    "random_state": 17,
}

# =============================================================
# MODEL PIPELINE
# =============================================================

def create_mlp_pipeline(mlp_parameters=None):
    """Create the preprocessing and MLP pipeline."""
    if mlp_parameters is None:
        mlp_parameters = MLP_PARAMETERS

    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        MLPClassifier(**mlp_parameters)
    )


def create_random_forest_pipeline(rf_parameters=None):
    """Create the preprocessing and Random Forest pipeline."""
    if rf_parameters is None:
        rf_parameters = RF_PARAMETERS

    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestClassifier(**rf_parameters)
    )


# =============================================================
# POSSESSION PREPARATION
# =============================================================

def create_possession_input_and_label_data(df, event=None, gap_threshold=0.12):
    """
    Split an event into possessions and create one input-data dictionary
    and a ground-truth array per possession.

    Returns
    -------
    possessions : list of dict
        Each dictionary contains defense_xy, offense_xy, ball_xyz,
        defender_ids, offensive_ids, time, game_clock, shot_clock, block_id.

    ground_truths : list of numpy arrays
        Each array has shape (T, 5).
    """
    df = df.copy()
    df["is_defender"] = df["is_defender"].astype(str).str.lower().isin(["true", "1", "yes"])
    df["player_id"] = pd.to_numeric(df["player_id"], errors="coerce")
    df["game_clock"] = pd.to_numeric(df["game_clock"], errors="coerce")
    df["shot_clock"] = pd.to_numeric(df["shot_clock"], errors="coerce")

    frame_groups = {}

    for (quarter, game_clock), frame in df.groupby(["quarter", "game_clock"], sort=False):
        frame_groups[(quarter, game_clock)] = frame.copy()

    frame_keys = sorted(frame_groups.keys(), key=lambda x: (x[0], -x[1]))
    frames = [frame_groups[key] for key in frame_keys]

    if not frames:
        return [], []

    def detect_possession_change(previous_frame, current_frame):
        previous_frame = previous_frame[previous_frame["player_id"] != -1]
        current_frame = current_frame[current_frame["player_id"] != -1]

        previous_labels = previous_frame.set_index("player_id")["is_defender"]
        current_labels = current_frame.set_index("player_id")["is_defender"]

        common_ids = previous_labels.index.intersection(current_labels.index)

        if len(common_ids) == 0:
            return False

        previous_common = previous_labels.loc[common_ids]
        current_common = current_labels.loc[common_ids]

        return not previous_common.equals(current_common)

    # Split frames into possession segments.
    possession_segments = []
    current_segment = [frames[0]]

    for i in range(1, len(frames)):
        previous_frame = frames[i - 1]
        current_frame = frames[i]

        quarter_changed = previous_frame["quarter"].iloc[0] != current_frame["quarter"].iloc[0]
        possession_changed = detect_possession_change(previous_frame, current_frame)

        if quarter_changed or possession_changed:
            possession_segments.append(current_segment)
            current_segment = [current_frame]
        else:
            current_segment.append(current_frame)

    possession_segments.append(current_segment)

    possessions = []
    ground_truths = []

    for possession_index, segment in enumerate(possession_segments):

        # Keep only frames containing exactly ten players.
        valid_segment = []

        for frame in segment:
            players_in_frame = frame[frame["player_id"] != -1]
            frame_defenders = players_in_frame[players_in_frame["is_defender"]]
            frame_offense = players_in_frame[~players_in_frame["is_defender"]]

            if (
                len(players_in_frame) == 10
                and players_in_frame["player_id"].nunique() == 10
                and len(frame_defenders) == 5
                and len(frame_offense) == 5
            ):
                valid_segment.append(frame)

        if not valid_segment:
            continue

        segment = valid_segment
        first_frame = segment[0]
        first_frame = first_frame[first_frame["player_id"] != -1]

        defenders = first_frame[first_frame["is_defender"]].copy()
        offense = first_frame[~first_frame["is_defender"]].copy()

        defender_ids = np.sort(defenders["player_id"].to_numpy(dtype=int))
        offensive_ids = np.sort(offense["player_id"].to_numpy(dtype=int))

        if len(defender_ids) != 5 or len(offensive_ids) != 5:
            raise ValueError(
                f"Event {event}, possession {possession_index}: "
                f"Expected 5 defenders and 5 offensive players, "
                f"found {len(defender_ids)} and {len(offensive_ids)}."
            )

        T = len(segment)

        defense_xy = np.full((T, 5, 2), np.nan, dtype=float)
        offense_xy = np.full((T, 5, 2), np.nan, dtype=float)
        ball_xyz = np.full((T, 3), np.nan, dtype=float)

        game_clock_array = np.full(T, np.nan, dtype=float)
        shot_clock_array = np.full(T, np.nan, dtype=float)

        time_array = np.zeros(T, dtype=float)
        block_id_array = np.zeros(T, dtype=int)
        ground_truth = np.full((T, 5), -1, dtype=int)

        for t, frame in enumerate(segment):
            frame = frame.copy()

            frame_defenders = frame[(frame["is_defender"]) & (frame["player_id"] != -1)].set_index("player_id")
            frame_offense = frame[(~frame["is_defender"]) & (frame["player_id"] != -1)].set_index("player_id")

            if set(frame_defenders.index) != set(defender_ids) or set(frame_offense.index) != set(offensive_ids):
                raise ValueError(
                    f"Event {event}, possession {possession_index} frame {t}: "
                    "Player identities or defensive roles changed within the possession."
                )

            defense_xy[t] = frame_defenders.loc[defender_ids, ["x_loc", "y_loc"]].to_numpy(dtype=float)
            offense_xy[t] = frame_offense.loc[offensive_ids, ["x_loc", "y_loc"]].to_numpy(dtype=float)

            ground_truth[t] = (
                pd.to_numeric(frame_defenders.loc[defender_ids, "guards_player_id"], errors="coerce")
                .fillna(-1)
                .to_numpy(dtype=int)
            )

            ball_rows = frame[frame["player_id"] == -1]

            if not ball_rows.empty:
                ball_row = ball_rows.iloc[0]
                ball_xyz[t] = [ball_row["x_loc"], ball_row["y_loc"], ball_row["radius"]]

            game_clock_array[t] = frame["game_clock"].iloc[0]
            shot_clock_array[t] = frame["shot_clock"].iloc[0]

            if t > 0:
                previous_clock = game_clock_array[t - 1]
                current_clock = game_clock_array[t]
                dt = previous_clock - current_clock

                if dt < 0:
                    raise ValueError(
                        f"Unexpected game-clock increase in event {event}, "
                        f"possession {possession_index}."
                    )

                time_array[t] = time_array[t - 1] + dt

            block_id_array[t] = int(np.floor(time_array[t] / gap_threshold))

        possession_data = {
            "defense_xy": defense_xy,
            "offense_xy": offense_xy,
            "ball_xyz": ball_xyz,
            "defender_ids": defender_ids,
            "offensive_ids": offensive_ids,
            "time": time_array,
            "game_clock": game_clock_array,
            "shot_clock": shot_clock_array,
            "block_id": block_id_array
        }

        possessions.append(possession_data)
        ground_truths.append(ground_truth)

    return possessions, ground_truths


# =============================================================
# HOOP AND IDEAL DEFENDER LOCATION
# =============================================================

def infer_defended_hoop(defense_xy, offense_xy):
    hoops = [LEFT_HOOP, RIGHT_HOOP]
    relative_distances = []

    for hoop_xy in hoops:
        hoop_x = hoop_xy[0]

        defender_dist = np.abs(defense_xy[:, :, 0] - hoop_x)
        offense_dist = np.abs(offense_xy[:, :, 0] - hoop_x)

        mean_defender_dist = np.nanmean(defender_dist)
        mean_offense_dist = np.nanmean(offense_dist)

        relative_distances.append(mean_defender_dist - mean_offense_dist)

    if not np.isfinite(relative_distances).all():
        raise ValueError("Could not infer the defended hoop.")

    defended_hoop_index = np.argmin(relative_distances)

    return np.asarray(hoops[defended_hoop_index], dtype=float)


def predict_defender_location(offense_xy, ball_xy, hoop_xy):
    offense_xy = np.asarray(offense_xy, dtype=float)
    hoop_xy = np.asarray(hoop_xy, dtype=float)

    if ball_xy is not None:
        ball_xy = np.asarray(ball_xy, dtype=float)
        return 0.62 * offense_xy + 0.11 * ball_xy + 0.27 * hoop_xy

    return (0.62 * offense_xy + 0.27 * hoop_xy) / 0.89


# =============================================================
# BASELINE PREDICTIONS
# =============================================================

def predict_baseline_ideal_defender_location(possession):
    """Predict defender assignments independently for every frame."""
    defense_xy = possession["defense_xy"]
    offense_xy = possession["offense_xy"]
    ball_xyz = possession["ball_xyz"]
    offensive_ids = possession["offensive_ids"]

    T = defense_xy.shape[0]

    if T == 0:
        return np.empty((0, 5), dtype=int)

    hoop_xy = infer_defended_hoop(defense_xy, offense_xy)
    prediction = np.full((T, 5), -1, dtype=int)

    for t in range(T):
        current_defense_xy = defense_xy[t]
        current_offense_xy = offense_xy[t]

        if not np.isfinite(current_defense_xy).all() or not np.isfinite(current_offense_xy).all():
            continue

        current_ball_xy = ball_xyz[t, :2]

        if not np.isfinite(current_ball_xy).all():
            current_ball_xy = None

        predicted_xy = np.array([
            predict_defender_location(offensive_player_xy, current_ball_xy, hoop_xy)
            for offensive_player_xy in current_offense_xy
        ])

        cost_matrix = np.linalg.norm(current_defense_xy[:, None, :] - predicted_xy[None, :, :], axis=2)

        defender_indices, offense_indices = linear_sum_assignment(cost_matrix)

        for di, oi in zip(defender_indices, offense_indices):
            prediction[t, di] = offensive_ids[oi]

    return prediction


def predict_baseline_closest_offensive_player(possession):
    """Assign defenders to offensive players by minimizing total distance."""
    defense_xy = possession["defense_xy"]
    offense_xy = possession["offense_xy"]
    offense_ids = possession["offensive_ids"]

    T = defense_xy.shape[0]
    n_defenders = defense_xy.shape[1]

    predictions = np.full((T, n_defenders), -1, dtype=int)

    for t in range(T):
        defenders = defense_xy[t]
        offense = offense_xy[t]

        if not np.isfinite(defenders).all() or not np.isfinite(offense).all():
            continue

        cost_matrix = np.linalg.norm(defenders[:, None, :] - offense[None, :, :], axis=2)

        defender_indices, offense_indices = linear_sum_assignment(cost_matrix)

        predictions[t, defender_indices] = np.asarray(offense_ids)[offense_indices]

    return predictions


# =============================================================
# MODEL LOADING AND PREDICTION
# =============================================================

@lru_cache(maxsize=1)
def load_trained_model():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"No trained MLP model found at: {MODEL_PATH}. "
            "Please train and save a model first."
        )

    print(f"Loading trained MLP model from: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_trained_rf_model():
    if not os.path.isfile(RF_MODEL_PATH):
        raise FileNotFoundError(
            f"No trained Random Forest model found at: {RF_MODEL_PATH}. "
            "Please train and save a model first."
        )

    print(f"Loading trained Random Forest model from: {RF_MODEL_PATH}")
    return joblib.load(RF_MODEL_PATH)


def predict_mlp_model(possession):
    """Load the saved MLP model and predict assignments for a possession."""
    model = load_trained_model()
    return predict_ml_model(possession, model, force_assignment=True)


def predict_random_forest(possession):
    """Load the saved Random Forest model and predict assignments."""
    model = load_trained_rf_model()
    return predict_ml_model(possession, model, force_assignment=True)


def predict_ml_model(possession, model, threshold=0.5, force_assignment=False):
    """
    Predict defensive assignments for every frame in a possession.

    Each defender is assigned independently to the offensive player
    with the highest predicted probability.
    """
    features = create_features(possession)

    trained_feature_count = getattr(model, "n_features_in_", features.shape[-1])

    if trained_feature_count in (11, 13, 15, 16):
        features = features[..., :trained_feature_count]

    T = features.shape[0]
    offensive_ids = possession["offensive_ids"]

    predictions = np.full((T, 5), -1, dtype=int)

    for t in range(T):
        frame_features = features[t]

        probabilities = model.predict_proba(
            frame_features.reshape(-1, frame_features.shape[-1])
        )[:, 1].reshape(5, 5)

        best_indices = np.argmax(probabilities, axis=1)

        for d in range(5):
            best_offensive_index = best_indices[d]
            best_probability = probabilities[d, best_offensive_index]

            if force_assignment or best_probability >= threshold:
                predictions[t, d] = offensive_ids[best_offensive_index]

    return predictions

def combine_predictions_by_voting(predictions, mlp_prediction):
    """Use the unique top vote; fall back to MLP whenever the top vote is tied."""
    predictions = [np.asarray(prediction) for prediction in predictions]
    combined = np.full(mlp_prediction.shape, -1, dtype=int)
    for index in np.ndindex(mlp_prediction.shape):
        votes = [int(prediction[index]) for prediction in predictions if int(prediction[index]) != -1]
        if not votes:
            combined[index] = mlp_prediction[index]
            continue
        values, counts = np.unique(votes, return_counts=True)
        winners = values[counts == counts.max()]
        combined[index] = winners[0] if len(winners) == 1 else mlp_prediction[index]
    return combined


def predict(possession):
    """Vote across the two baselines, MLP, and Random Forest."""
    prediction_ideal = predict_baseline_ideal_defender_location(possession)
    prediction_closest = predict_baseline_closest_offensive_player(possession)
    prediction_mlp = predict_mlp_model(possession)
    prediction_rf = predict_random_forest(possession)
    return combine_predictions_by_voting([prediction_ideal, prediction_closest, prediction_mlp, prediction_rf], prediction_mlp)

# =============================================================
# FEATURE ENGINEERING
# =============================================================

def create_features(possession):
    """
    Create spatial and temporal features for every defender/offense pair.

    Returns an array with shape (T, 5, 5, 17).
    """
    spatial_features = create_spatial_features(possession)
    temporal_features = create_temporal_features(possession)

    return np.concatenate((spatial_features, temporal_features), axis=3)


def create_spatial_features(possession):
    """
    Create 14 spatial features for every defender/offense pair.

    Feature order:
      0: Relative defender-to-offensive-player X distance
      1: Relative defender-to-offensive-player Y distance
      2: Relative defender-to-ideal-location X distance
      3: Relative defender-to-ideal-location Y distance
      4: Relative defender-to-ball X distance
      5: Relative defender-to-ball Y distance
      6: Relative defender-to-hoop X distance
      7: Relative defender-to-hoop Y distance
      8: Euclidean defender-to-offensive-player distance
      9: Euclidean defender-to-ideal-location distance
     10: Defender proximity rank to offensive player
     11: Offensive-player proximity rank to defender
     12: At least two defenders within five feet
     13: At least two defenders within one foot

    Returns
    -------
    features : numpy array
        Shape (T, n_defenders, n_offense, 14).
    """
    defense_xy = possession["defense_xy"]
    offense_xy = possession["offense_xy"]
    ball_xyz = possession["ball_xyz"]

    T = defense_xy.shape[0]
    n_defenders = defense_xy.shape[1]
    n_offense = offense_xy.shape[1]

    hoop_xy = infer_defended_hoop(defense_xy, offense_xy)

    defended_hoop_coeff = -1.0

    if hoop_xy[0] == 5.25:
        defended_hoop_coeff = 1.0

    features = np.full((T, n_defenders, n_offense, 14), np.nan, dtype=float)

    for t in range(T):
        current_defense_xy = defense_xy[t]
        current_offense_xy = offense_xy[t]

        current_ball_xy = ball_xyz[t, :2]

        if not np.isfinite(current_ball_xy).all():
            current_ball_xy = None

        if not np.isfinite(current_defense_xy).all() or not np.isfinite(current_offense_xy).all():
            continue

        # ---------------------------------------------------------
        # 1. Original eight relative spatial features
        # ---------------------------------------------------------

        for d in range(n_defenders):
            for o in range(n_offense):

                # Defender-to-offensive-player distance.
                rel_dis_D_O_X = defended_hoop_coeff * (current_defense_xy[d, 0] - current_offense_xy[o, 0]) / COURT_SIZE_X
                rel_dis_D_O_Y = (current_defense_xy[d, 1] - current_offense_xy[o, 1]) / COURT_SIZE_Y

                # Defender-to-ideal-location distance.
                ideal_defender_location = predict_defender_location(current_offense_xy[o], current_ball_xy, hoop_xy)

                rel_dis_D_I_X = defended_hoop_coeff * (current_defense_xy[d, 0] - ideal_defender_location[0]) / COURT_SIZE_X
                rel_dis_D_I_Y = (current_defense_xy[d, 1] - ideal_defender_location[1]) / COURT_SIZE_Y

                # Defender-to-ball distance.
                if current_ball_xy is not None:
                    rel_dis_D_B_X = defended_hoop_coeff * (current_defense_xy[d, 0] - current_ball_xy[0]) / COURT_SIZE_X
                    rel_dis_D_B_Y = (current_defense_xy[d, 1] - current_ball_xy[1]) / COURT_SIZE_Y
                else:
                    rel_dis_D_B_X = 1.0
                    rel_dis_D_B_Y = 1.0

                # Defender-to-hoop distance.
                rel_dis_D_H_X = defended_hoop_coeff * (current_defense_xy[d, 0] - hoop_xy[0]) / COURT_SIZE_X
                rel_dis_D_H_Y = (current_defense_xy[d, 1] - hoop_xy[1]) / COURT_SIZE_Y

                features[t, d, o, 0] = rel_dis_D_O_X
                features[t, d, o, 1] = rel_dis_D_O_Y
                features[t, d, o, 2] = rel_dis_D_I_X
                features[t, d, o, 3] = rel_dis_D_I_Y
                features[t, d, o, 4] = rel_dis_D_B_X
                features[t, d, o, 5] = rel_dis_D_B_Y
                features[t, d, o, 6] = rel_dis_D_H_X
                features[t, d, o, 7] = rel_dis_D_H_Y

        # ---------------------------------------------------------
        # 2. Euclidean distances
        # ---------------------------------------------------------

        x_distance = features[t, :, :, 0] * COURT_SIZE_X
        y_distance = features[t, :, :, 1] * COURT_SIZE_Y

        distances = np.hypot(x_distance, y_distance)

        ideal_x = features[t, :, :, 2] * COURT_SIZE_X
        ideal_y = features[t, :, :, 3] * COURT_SIZE_Y

        ideal_distances = np.hypot(ideal_x, ideal_y)

        features[t, :, :, 8] = distances
        features[t, :, :, 9] = ideal_distances

        # ---------------------------------------------------------
        # 3. Proximity ranks and defender density
        # ---------------------------------------------------------

        for o in range(n_offense):
            defender_distances = distances[:, o]

            for d in range(n_defenders):
                distance = defender_distances[d]

                # Rank of defender among defenders relative to this offensive player.
                if np.isfinite(distance):
                    features[t, d, o, 10] = 1 + np.sum(defender_distances < distance)

                # Rank of offensive player among offensive players relative to this defender.
                offensive_distances = distances[d, :]

                if np.isfinite(distance):
                    features[t, d, o, 11] = 1 + np.sum(offensive_distances < distance)

            # Defender density around the offensive player.
            if np.isfinite(defender_distances).all():
                within_five_feet = np.sum(defender_distances <= 5)
                within_one_foot = np.sum(defender_distances <= 1)

                features[t, :, o, 12] = 1 if within_five_feet >= 2 else 0
                features[t, :, o, 13] = 1 if within_one_foot >= 2 else 0

    return features


def create_temporal_features(possession):
    """
    Create temporal features for each defender/offensive-player pair.

    Feature order:
      0: Normalized velocity cross-correlation
      1: Normalized acceleration cross-correlation
      2: Normalized time
    """
    defense_xy = np.asarray(possession["defense_xy"], dtype=float)
    offense_xy = np.asarray(possession["offense_xy"], dtype=float)

    T = defense_xy.shape[0]
    n_defenders = defense_xy.shape[1]
    n_offense = offense_xy.shape[1]

    dt = 0.04
    lag_frames = int(round(0.4 / dt))
    window_frames = int(round(4.0 / dt))

    cross_correlation_features = np.zeros((T, n_defenders, n_offense, 2), dtype=float)

    def calculate_motion_vectors(player_xy):
        velocity = np.zeros_like(player_xy, dtype=float)
        acceleration = np.zeros_like(player_xy, dtype=float)

        if T == 0:
            return velocity, acceleration

        for p in range(player_xy.shape[1]):
            x = player_xy[:, p, 0]
            y = player_xy[:, p, 1]

            if T >= 3:
                win = min(25, T if T % 2 == 1 else T - 1)

                vx = savgol_filter(x, win, 2, deriv=1, delta=dt, mode="interp")
                vy = savgol_filter(y, win, 2, deriv=1, delta=dt, mode="interp")

                ax = savgol_filter(x, win, 2, deriv=2, delta=dt, mode="interp")
                ay = savgol_filter(y, win, 2, deriv=2, delta=dt, mode="interp")

            elif T == 2:
                vx = np.gradient(x, dt)
                vy = np.gradient(y, dt)

                ax = np.gradient(vx, dt)
                ay = np.gradient(vy, dt)

            else:
                vx = np.zeros(T)
                vy = np.zeros(T)
                ax = np.zeros(T)
                ay = np.zeros(T)

            velocity[:, p, 0] = vx
            velocity[:, p, 1] = vy

            acceleration[:, p, 0] = ax
            acceleration[:, p, 1] = ay

        return velocity, acceleration

    def normalized_fixed_lag_correlation(x, y, timestep):
        half_window = window_frames // 2

        start = max(0, timestep - half_window)
        end = min(T, timestep + (window_frames - half_window))

        if end - start <= lag_frames:
            return 0.0

        x_segment = x[start:end - lag_frames]
        y_segment = y[start + lag_frames:end]

        valid = np.isfinite(x_segment).all(axis=1) & np.isfinite(y_segment).all(axis=1)

        x_segment = x_segment[valid]
        y_segment = y_segment[valid]

        if len(x_segment) == 0:
            return 0.0

        numerator = np.sum(x_segment * y_segment)

        denominator = np.linalg.norm(x_segment) * np.linalg.norm(y_segment)

        if not np.isfinite(denominator) or denominator <= 0:
            return 0.0

        return float(numerator / denominator)

    velocity_defense, acceleration_defense = calculate_motion_vectors(defense_xy)
    velocity_offense, acceleration_offense = calculate_motion_vectors(offense_xy)

    for t in range(T):
        for d in range(n_defenders):
            for o in range(n_offense):
                cross_correlation_features[t, d, o, 0] = normalized_fixed_lag_correlation(
                    velocity_offense[:, o, :], velocity_defense[:, d, :], t
                )

                cross_correlation_features[t, d, o, 1] = normalized_fixed_lag_correlation(
                    acceleration_offense[:, o, :], acceleration_defense[:, d, :], t
                )

    time = possession["time"]

    time_min = np.min(time)
    time_max = np.max(time)

    if time_max > time_min:
        normalized_time = (time - time_min) / (time_max - time_min)
    else:
        normalized_time = np.zeros_like(time)

    time_feature = np.broadcast_to(normalized_time[:, None, None, None], (len(time), 5, 5, 1))

    return np.concatenate((cross_correlation_features, time_feature), axis=3)


# =============================================================
# EVALUATION AND POSSESSION FILTERING
# =============================================================

def evaluate_possession(prediction, ground_truth):
    if prediction.shape != ground_truth.shape:
        raise ValueError(
            f"Shape of prediction data {prediction.shape} is not equal "
            f"to shape of ground truth data {ground_truth.shape}."
        )

    return np.mean(prediction == ground_truth)


def trim_possession_to_fully_assigned(possession, ground_truth):
    """
    Trim the beginning and end to the first/last fully assigned frame.
    Invalid frames inside this interval are retained.
    """
    fully_assigned = np.all(ground_truth != -1, axis=1)
    valid_indices = np.flatnonzero(fully_assigned)

    if len(valid_indices) == 0:
        return None, None

    start = valid_indices[0]
    end = valid_indices[-1] + 1

    trimmed_possession = possession.copy()

    frame_keys = [
        "defense_xy", "offense_xy", "ball_xyz", "time",
        "game_clock", "shot_clock", "block_id"
    ]

    for key in frame_keys:
        trimmed_possession[key] = possession[key][start:end].copy()

    return trimmed_possession, ground_truth[start:end].copy()


def get_valid_defender_mask(ground_truth):
    """
    Return a (T, 5) mask identifying defenders with a valid assignment.

    A defender is valid if their assignment is not -1.
    Multiple defenders may be assigned to the same offensive player.
    """
    if not skip_unknown_match_ups:
        return np.ones(ground_truth.shape, dtype=bool)

    return ground_truth != -1


# =============================================================
# MAIN PROGRAM
# =============================================================

if __name__ == "__main__":

    # ---------------------------------------------------------
    # 1. Load labeled data for all events
    # ---------------------------------------------------------

    event_data = {}

    search_pattern = os.path.join("data", input_pattern.format("*"))
    matching_files = sorted(glob.glob(search_pattern))

    event_pattern_regex = re.compile(
        "^" + re.escape(input_pattern).replace(r"\{\}", r"(\d+)") + "$"
    )

    for file_path in matching_files:
        filename = os.path.basename(file_path)
        match = event_pattern_regex.match(filename)

        if match is None:
            continue

        event = int(match.group(1))
        df = pd.read_csv(file_path)

        event_data[event] = df

        print(f"Event {event}: {len(df)} rows, {df['game_clock'].nunique()} frames")

    if not event_data:
        raise FileNotFoundError(f"No labeled event files found matching: {search_pattern}")

    possession_data = []
    ground_truth_data = []

    for event, df in event_data.items():
        possessions, ground_truths = create_possession_input_and_label_data(df, event=event, gap_threshold=0.12)

        discarded_possessions = 0

        for possession, ground_truth in zip(possessions, ground_truths):
            if trim_possessions_to_fully_assigned:
                possession_to_add, ground_truth_to_add = trim_possession_to_fully_assigned(possession, ground_truth)

                if possession_to_add is None:
                    discarded_possessions += 1
                    continue

            else:
                possession_to_add = possession
                ground_truth_to_add = ground_truth

            possession_data.append(possession_to_add)
            ground_truth_data.append(ground_truth_to_add)

        if trim_possessions_to_fully_assigned:
            print(
                f"Event {event}: {len(possessions)} original possessions, "
                f"{discarded_possessions} discarded by trimming"
            )
        else:
            print(f"Event {event}: {len(possessions)} possessions retained without trimming")

    if len(possession_data) != len(ground_truth_data):
        raise ValueError("Possession and ground truth do not have the same length")

    n_splits = 5

    if len(possession_data) < n_splits:
        raise ValueError(
            f"At least {n_splits} retained possessions are required for "
            f"{n_splits}-fold cross-validation; found {len(possession_data)}."
        )

    # ---------------------------------------------------------
    # 2. Prepare samples for cross-validation and training
    # ---------------------------------------------------------

    def prepare_samples(indices):
        input_data = []
        output_data = []

        for i in indices:
            possession = possession_data[i]
            ground_truth = ground_truth_data[i]

            features = create_features(possession)

            T = features.shape[0]
            num_features = features.shape[-1]

            if ground_truth.shape != (T, 5):
                raise ValueError(
                    f"Unexpected ground truth shape in possession {i}: "
                    f"{ground_truth.shape}"
                )

            features = features.copy()
            features[~np.isfinite(features)] = np.nan
            features = features.reshape(T, 5, 5, num_features)

            labels = np.zeros((T, 5, 5), dtype=int)
            offensive_ids = possession["offensive_ids"]

            for t in range(T):
                for d in range(5):
                    guarded_player_id = ground_truth[t, d]

                    if guarded_player_id == -1:
                        continue

                    offensive_player_indices = np.where(offensive_ids == guarded_player_id)[0]

                    if len(offensive_player_indices) == 1:
                        labels[t, d, offensive_player_indices[0]] = 1

                    elif len(offensive_player_indices) > 1:
                        raise ValueError(
                            f"Duplicate offensive player ID {guarded_player_id} in possession {i}"
                        )

            # Filter individual defender/frame samples.
            # Each retained defender contributes five candidate matchups.
            if skip_unknown_match_ups:
                valid_defenders = get_valid_defender_mask(ground_truth)
                features = features[valid_defenders]
                labels = labels[valid_defenders]

            input_data.append(features.reshape(-1, num_features))
            output_data.append(labels.reshape(-1))

        if not input_data:
            raise ValueError("No possessions were supplied to prepare_samples().")

        X = np.concatenate(input_data, axis=0)
        Y = np.concatenate(output_data, axis=0)

        if len(Y) == 0:
            raise ValueError(
                "No valid defender matchups remain after filtering. "
                "Check skip_unkown_match_ups and the ground-truth labels."
            )

        return X, Y

    # ---------------------------------------------------------
    # 3. Five-fold cross-validation
    # ---------------------------------------------------------

    threshold = 0.5
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=17)

    all_y_true_binary = []
    all_y_pred_binary = []
    all_y_score_binary = []

    all_y_pred_rf_binary = []
    all_y_score_rf_binary = []
    all_y_pred_combined_binary = []

    correct_predictions_ml = 0
    total_predictions_ml = 0

    correct_predictions_rf = 0
    total_predictions_rf = 0
    correct_predictions_combined = 0
    total_predictions_combined = 0

    correct_predictions_ideal = 0
    total_predictions_ideal = 0

    correct_predictions_closest = 0
    total_predictions_closest = 0

    threshold_results = {
        value: {"y_true": [], "y_pred": []}
        for value in thresholds
    }

    possession_indices = np.arange(len(possession_data))

    for fold, (train_indices, test_indices) in enumerate(kfold.split(possession_indices), start=1):

        print(f"{'=' * 20} Fold {fold}/{n_splits} {'=' * 20}")
        print("Training possessions:", len(train_indices))
        print("Test possessions:", len(test_indices))

        X_train, Y_train = prepare_samples(train_indices)

        print("X_train shape:", X_train.shape)
        print("Y_train shape:", Y_train.shape)
        print("Training positives:", np.sum(Y_train == 1))
        print("Training negatives:", np.sum(Y_train == 0))

        if len(np.unique(Y_train)) < 2:
            raise ValueError(
                f"Fold {fold} contains only one training class; "
                "the model requires positive and negative samples."
            )

        model = create_mlp_pipeline()
        model.fit(X_train, Y_train)

        rf_model = create_random_forest_pipeline()
        rf_model.fit(X_train, Y_train)

        fold_correct_ml = 0
        fold_correct_rf = 0
        fold_total_rf = 0
        fold_correct_combined = 0
        fold_total_combined = 0
        fold_total_ml = 0

        fold_correct_ideal = 0
        fold_total_ideal = 0

        fold_correct_closest = 0
        fold_total_closest = 0

        fold_y_true = []
        fold_y_pred = []
        fold_y_score = []

        fold_y_pred_rf = []
        fold_y_score_rf = []
        fold_y_pred_combined = []

        fold_threshold_data = {
            value: {"y_true": [], "y_pred": []}
            for value in thresholds
        }

        for i in test_indices:
            possession = possession_data[i]
            ground_truth = ground_truth_data[i]

            evaluation_mask = get_valid_defender_mask(ground_truth)
            n_valid_defenders = int(np.sum(evaluation_mask))

            predictions = predict_ml_model(possession, model, threshold=threshold, force_assignment=True)
            predictions_rf = predict_ml_model(possession, rf_model, threshold=threshold, force_assignment=True)
            prediction_ideal = predict_baseline_ideal_defender_location(possession)
            prediction_closest = predict_baseline_closest_offensive_player(possession)
            predictions_combined = combine_predictions_by_voting([prediction_ideal, prediction_closest, predictions, predictions_rf], predictions)

            correct_ml = np.sum((predictions == ground_truth)[evaluation_mask])
            correct_rf = np.sum((predictions_rf == ground_truth)[evaluation_mask])
            correct_combined = np.sum((predictions_combined == ground_truth)[evaluation_mask])

            correct_predictions_ml += correct_ml
            total_predictions_ml += n_valid_defenders

            correct_predictions_rf += correct_rf
            total_predictions_rf += n_valid_defenders
            correct_predictions_combined += correct_combined
            total_predictions_combined += n_valid_defenders

            fold_correct_ml += correct_ml
            fold_total_ml += n_valid_defenders
            fold_correct_rf += correct_rf
            fold_total_rf += n_valid_defenders
            fold_correct_combined += correct_combined
            fold_total_combined += n_valid_defenders

            correct_ideal = np.sum((prediction_ideal == ground_truth)[evaluation_mask])
            correct_closest = np.sum((prediction_closest == ground_truth)[evaluation_mask])

            correct_predictions_ideal += correct_ideal
            total_predictions_ideal += n_valid_defenders

            correct_predictions_closest += correct_closest
            total_predictions_closest += n_valid_defenders

            fold_correct_ideal += correct_ideal
            fold_total_ideal += n_valid_defenders

            fold_correct_closest += correct_closest
            fold_total_closest += n_valid_defenders

            T = ground_truth.shape[0]
            offensive_ids = possession["offensive_ids"]

            offensive_id_to_index = {
                player_id: j for j, player_id in enumerate(offensive_ids)
            }

            y_true_binary = np.zeros((T, 5, 5), dtype=int)
            y_pred_binary = np.zeros((T, 5, 5), dtype=int)

            for t in range(T):
                for d in range(5):
                    true_player_id = ground_truth[t, d]

                    if true_player_id in offensive_id_to_index:
                        y_true_binary[t, d, offensive_id_to_index[true_player_id]] = 1

                    predicted_player_id = predictions[t, d]

                    if predicted_player_id in offensive_id_to_index:
                        y_pred_binary[t, d, offensive_id_to_index[predicted_player_id]] = 1

            y_pred_rf_binary = np.zeros((T, 5, 5), dtype=int)
            y_pred_combined_binary = np.zeros((T, 5, 5), dtype=int)
            for t in range(T):
                for d in range(5):
                    predicted_player_id = predictions_rf[t, d]
                    if predicted_player_id in offensive_id_to_index:
                        y_pred_rf_binary[t, d, offensive_id_to_index[predicted_player_id]] = 1
                    combined_player_id = predictions_combined[t, d]
                    if combined_player_id in offensive_id_to_index:
                        y_pred_combined_binary[t, d, offensive_id_to_index[combined_player_id]] = 1

            # Keep only valid defenders.
            fold_y_true.append(y_true_binary[evaluation_mask].reshape(-1))
            fold_y_pred.append(y_pred_binary[evaluation_mask].reshape(-1))
            fold_y_pred_rf.append(y_pred_rf_binary[evaluation_mask].reshape(-1))
            fold_y_pred_combined.append(y_pred_combined_binary[evaluation_mask].reshape(-1))

            # Out-of-fold probabilities for ROC/AUC for both learned models.
            features = create_features(possession)
            features[~np.isfinite(features)] = np.nan
            frame_features = features.reshape(T, 25, features.shape[-1])
            flat_frame_features = frame_features.reshape(-1, frame_features.shape[-1])

            matchup_probabilities = model.predict_proba(flat_frame_features)[:, 1].reshape(T, 5, 5)
            matchup_probabilities_rf = rf_model.predict_proba(flat_frame_features)[:, 1].reshape(T, 5, 5)

            fold_y_score.append(matchup_probabilities[evaluation_mask].reshape(-1))
            fold_y_score_rf.append(matchup_probabilities_rf[evaluation_mask].reshape(-1))

            for threshold_value in thresholds:
                threshold_predictions = predict_ml_model(possession, model, threshold=threshold_value)

                y_threshold_pred = np.zeros((T, 5, 5), dtype=int)

                for t in range(T):
                    for d in range(5):
                        predicted_player_id = threshold_predictions[t, d]

                        if predicted_player_id in offensive_id_to_index:
                            y_threshold_pred[t, d, offensive_id_to_index[predicted_player_id]] = 1

                fold_threshold_data[threshold_value]["y_true"].append(y_true_binary[evaluation_mask].reshape(-1))
                fold_threshold_data[threshold_value]["y_pred"].append(y_threshold_pred[evaluation_mask].reshape(-1))

        fold_y_true = np.concatenate(fold_y_true)
        fold_y_pred = np.concatenate(fold_y_pred)
        fold_y_score = np.concatenate(fold_y_score)
        fold_y_pred_rf = np.concatenate(fold_y_pred_rf)
        fold_y_score_rf = np.concatenate(fold_y_score_rf)
        fold_y_pred_combined = np.concatenate(fold_y_pred_combined)

        all_y_true_binary.append(fold_y_true)
        all_y_pred_binary.append(fold_y_pred)
        all_y_score_binary.append(fold_y_score)
        all_y_pred_rf_binary.append(fold_y_pred_rf)
        all_y_score_rf_binary.append(fold_y_score_rf)
        all_y_pred_combined_binary.append(fold_y_pred_combined)

        for threshold_value in thresholds:
            threshold_results[threshold_value]["y_true"].extend(fold_threshold_data[threshold_value]["y_true"])
            threshold_results[threshold_value]["y_pred"].extend(fold_threshold_data[threshold_value]["y_pred"])

        print("Fold frame-weighted accuracy:")
        print("Ideal defender location accuracy:", fold_correct_ideal / fold_total_ideal if fold_total_ideal else np.nan)
        print("Closest offensive player accuracy:", fold_correct_closest / fold_total_closest if fold_total_closest else np.nan)
        print("MLP model accuracy:", fold_correct_ml / fold_total_ml if fold_total_ml else np.nan)
        print("Random Forest accuracy:", fold_correct_rf / fold_total_rf if fold_total_rf else np.nan)
        print("Combined model accuracy:", fold_correct_combined / fold_total_combined if fold_total_combined else np.nan)

        print("MLP fold precision:", precision_score(fold_y_true, fold_y_pred, zero_division=0))
        print("MLP fold recall:", recall_score(fold_y_true, fold_y_pred, zero_division=0))
        print("MLP fold F1:", f1_score(fold_y_true, fold_y_pred, zero_division=0))
        print("RF fold precision:", precision_score(fold_y_true, fold_y_pred_rf, zero_division=0))
        print("RF fold recall:", recall_score(fold_y_true, fold_y_pred_rf, zero_division=0))
        print("RF fold F1:", f1_score(fold_y_true, fold_y_pred_rf, zero_division=0))
        print("Combined fold precision:", precision_score(fold_y_true, fold_y_pred_combined, zero_division=0))
        print("Combined fold recall:", recall_score(fold_y_true, fold_y_pred_combined, zero_division=0))
        print("Combined fold F1:", f1_score(fold_y_true, fold_y_pred_combined, zero_division=0))

    # ---------------------------------------------------------
    # 4. Overall cross-validation results
    # ---------------------------------------------------------

    if total_predictions_ml == 0 or total_predictions_rf == 0:
        raise ValueError("No valid defender matchups available for evaluation.")

    Y_true_assignments = np.concatenate(all_y_true_binary)
    Y_pred_assignments = np.concatenate(all_y_pred_binary)
    Y_pred_rf_assignments = np.concatenate(all_y_pred_rf_binary)
    Y_pred_combined_assignments = np.concatenate(all_y_pred_combined_binary)

    print("=" * 20 + " Overall 5-fold CV results " + "=" * 20)

    print("Overall frame-weighted accuracy:")

    print("Ideal defender location baseline:", correct_predictions_ideal / total_predictions_ideal)
    print("Closest offensive player baseline:", correct_predictions_closest / total_predictions_closest)
    print("MLP:", correct_predictions_ml / total_predictions_ml)
    print("Random Forest:", correct_predictions_rf / total_predictions_rf)
    print("Combined model:", correct_predictions_combined / total_predictions_combined)

    print("Pooled constrained assignment metrics – MLP:")
    print("Precision:", precision_score(Y_true_assignments, Y_pred_assignments, zero_division=0))
    print("Recall:", recall_score(Y_true_assignments, Y_pred_assignments, zero_division=0))
    print("F1 score:", f1_score(Y_true_assignments, Y_pred_assignments, zero_division=0))

    print("Pooled constrained assignment metrics – Random Forest:")
    print("Precision:", precision_score(Y_true_assignments, Y_pred_rf_assignments, zero_division=0))
    print("Recall:", recall_score(Y_true_assignments, Y_pred_rf_assignments, zero_division=0))
    print("F1 score:", f1_score(Y_true_assignments, Y_pred_rf_assignments, zero_division=0))

    print("Pooled constrained assignment metrics – Combined model:")
    print("Precision:", precision_score(Y_true_assignments, Y_pred_combined_assignments, zero_division=0))
    print("Recall:", recall_score(Y_true_assignments, Y_pred_combined_assignments, zero_division=0))
    print("F1 score:", f1_score(Y_true_assignments, Y_pred_combined_assignments, zero_division=0))

    print("MLP confusion matrix:")
    print(confusion_matrix(Y_true_assignments, Y_pred_assignments))
    print("Random Forest confusion matrix:")
    print(confusion_matrix(Y_true_assignments, Y_pred_rf_assignments))
    print("Combined model confusion matrix:")
    print(confusion_matrix(Y_true_assignments, Y_pred_combined_assignments))

    print("MLP classification report:")
    print(classification_report(Y_true_assignments, Y_pred_assignments, zero_division=0))
    print("Random Forest classification report:")
    print(classification_report(Y_true_assignments, Y_pred_rf_assignments, zero_division=0))
    print("Combined model classification report:")
    print(classification_report(Y_true_assignments, Y_pred_combined_assignments, zero_division=0))

    # ---------------------------------------------------------
    # 5. ROC curve and AUC using pooled out-of-fold probabilities
    # ---------------------------------------------------------

    Y_score_assignments = np.concatenate(all_y_score_binary)
    Y_score_rf_assignments = np.concatenate(all_y_score_rf_binary)

    if len(np.unique(Y_true_assignments)) < 2:
        raise ValueError("ROC/AUC evaluation requires both positive and negative labels.")

    false_positive_rate, true_positive_rate, roc_thresholds = roc_curve(
        Y_true_assignments, Y_score_assignments
    )
    auc_value = roc_auc_score(Y_true_assignments, Y_score_assignments)

    rf_false_positive_rate, rf_true_positive_rate, rf_roc_thresholds = roc_curve(
        Y_true_assignments, Y_score_rf_assignments
    )
    rf_auc_value = roc_auc_score(Y_true_assignments, Y_score_rf_assignments)

    print(f"MLP out-of-fold ROC AUC: {auc_value:.4f}")
    print(f"Random Forest out-of-fold ROC AUC: {rf_auc_value:.4f}")

    plt.figure(figsize=(7, 6))

    plt.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"MLP ROC curve (AUC = {auc_value:.4f})"
    )
    plt.plot(
        rf_false_positive_rate,
        rf_true_positive_rate,
        label=f"Random Forest ROC curve (AUC = {rf_auc_value:.4f})"
    )

    plt.plot([0, 1], [0, 1], linestyle="--", label="No-skill classifier")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve – Five-Fold Cross-Validation")

    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # 6. Explore probability thresholds across held-out folds
    # ---------------------------------------------------------

    print("Threshold evaluation across all held-out folds:")

    for threshold_value in thresholds:
        y_true = np.concatenate(threshold_results[threshold_value]["y_true"])
        y_pred = np.concatenate(threshold_results[threshold_value]["y_pred"])

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        print(
            f"Threshold: {threshold_value:.2f} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | F1: {f1:.4f}"
        )

    # ---------------------------------------------------------
    # 7. Optional hyperparameter optimization
    # ---------------------------------------------------------
    if hyperparameter_optimization:

        print("\n" + "=" * 20 + " Hyperparameter optimization " + "=" * 20)

        # Candidate hyperparameters.
        parameter_grid = {
            "hidden_layer_sizes": [(6, 2), (8, 2), (9, 3), (10, 3), (12, 4)],
            "alpha": [0.005, 0.01, 0.015],
            "learning_rate_init": [0.0005, 0.001]
        }

        from itertools import product

        parameter_names = list(parameter_grid.keys())

        parameter_combinations = [
            dict(zip(parameter_names, values))
            for values in product(*parameter_grid.values())
        ]

        optimization_results = []

        for candidate_index, candidate_parameters in enumerate(
            parameter_combinations, start=1
        ):

            print("\n" + "=" * 20)
            print(
                f"Candidate {candidate_index}/{len(parameter_combinations)}: "
                f"{candidate_parameters}"
            )
            print("=" * 20)

            candidate_correct = 0
            candidate_total = 0

            candidate_y_true = []
            candidate_y_pred = []

            # Same five-fold splits as regular evaluation.
            for fold, (train_indices, test_indices) in enumerate(
                kfold.split(possession_indices), start=1
            ):

                print(f"\nFold {fold}/{n_splits}")

                X_train, Y_train = prepare_samples(train_indices)

                if len(np.unique(Y_train)) < 2:
                    raise ValueError(
                        f"Fold {fold} contains only one training class."
                    )

                current_parameters = MLP_PARAMETERS.copy()
                current_parameters.update(candidate_parameters)

                model = create_mlp_pipeline(current_parameters)
                model.fit(X_train, Y_train)

                fold_correct = 0
                fold_total = 0

                fold_y_true = []
                fold_y_pred = []

                for i in test_indices:

                    possession = possession_data[i]
                    ground_truth = ground_truth_data[i]

                    T = ground_truth.shape[0]
                    offensive_ids = possession["offensive_ids"]

                    evaluation_mask = get_valid_defender_mask(ground_truth)

                    # -------------------------------------------------
                    # 1. Frame-weighted assignment accuracy
                    # -------------------------------------------------

                    predictions = predict_ml_model(
                        possession,
                        model,
                        threshold=threshold,
                        force_assignment=True
                    )

                    correct = np.sum(
                        (predictions == ground_truth)[evaluation_mask]
                    )

                    total = int(np.sum(evaluation_mask))

                    fold_correct += correct
                    fold_total += total

                    # -------------------------------------------------
                    # 2. Binary assignment predictions
                    # -------------------------------------------------

                    offensive_id_to_index = {
                        player_id: j
                        for j, player_id in enumerate(offensive_ids)
                    }

                    y_true_binary = np.zeros((T, 5, 5), dtype=int)
                    y_pred_binary = np.zeros((T, 5, 5), dtype=int)

                    for t in range(T):
                        for d in range(5):

                            true_player_id = ground_truth[t, d]

                            if true_player_id in offensive_id_to_index:
                                y_true_binary[
                                    t, d,
                                    offensive_id_to_index[true_player_id]
                                ] = 1

                            predicted_player_id = predictions[t, d]

                            if predicted_player_id in offensive_id_to_index:
                                y_pred_binary[
                                    t, d,
                                    offensive_id_to_index[predicted_player_id]
                                ] = 1

                    fold_y_true.append(
                        y_true_binary[evaluation_mask].reshape(-1)
                    )

                    fold_y_pred.append(
                        y_pred_binary[evaluation_mask].reshape(-1)
                    )

                # -----------------------------------------------------
                # End of fold evaluation
                # -----------------------------------------------------

                fold_y_true = np.concatenate(fold_y_true)
                fold_y_pred = np.concatenate(fold_y_pred)

                candidate_y_true.append(fold_y_true)
                candidate_y_pred.append(fold_y_pred)

                candidate_correct += fold_correct
                candidate_total += fold_total

                fold_precision = precision_score(
                    fold_y_true,
                    fold_y_pred,
                    zero_division=0
                )

                fold_recall = recall_score(
                    fold_y_true,
                    fold_y_pred,
                    zero_division=0
                )

                fold_f1 = f1_score(
                    fold_y_true,
                    fold_y_pred,
                    zero_division=0
                )

                fold_accuracy = (
                    fold_correct / fold_total
                    if fold_total else np.nan
                )

                print(f"Frame-weighted accuracy: {fold_accuracy:.4f}")
                #print(f"Precision: {fold_precision:.4f}")
                #print(f"Recall: {fold_recall:.4f}")
                #print(f"F1 score: {fold_f1:.4f}")

            # ---------------------------------------------------------
            # 3. Overall pooled five-fold evaluation
            # ---------------------------------------------------------

            Y_true = np.concatenate(candidate_y_true)
            Y_pred = np.concatenate(candidate_y_pred)

            accuracy = (
                candidate_correct / candidate_total
                if candidate_total else np.nan
            )

            precision = precision_score(
                Y_true, Y_pred, zero_division=0
            )

            recall = recall_score(
                Y_true, Y_pred, zero_division=0
            )

            f1 = f1_score(
                Y_true, Y_pred, zero_division=0
            )

            print("\nPooled five-fold results:")
            print(f"Frame-weighted accuracy: {accuracy:.4f}")
            #print(f"Precision: {precision:.4f}")
            #print(f"Recall: {recall:.4f}")
            #print(f"F1 score: {f1:.4f}")

            optimization_results.append({
                "parameters": candidate_parameters,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1
            })

        # ---------------------------------------------------------
        # 4. Display comparison of all hyperparameter combinations
        # ---------------------------------------------------------

        print("\n" + "=" * 20 + " Optimization summary " + "=" * 20)

        for result in optimization_results:

            print("\nParameters:", result["parameters"])
            print(f"Accuracy:  {result['accuracy']:.4f}")
            #print(f"Precision: {result['precision']:.4f}")
            #print(f"Recall:    {result['recall']:.4f}")
            #print(f"F1 score:  {result['f1']:.4f}")


    # ---------------------------------------------------------
    # 8. Train final models on all available data and save them
    # ---------------------------------------------------------
    # This runs after cross-validation and also when optional
    # hyperparameter optimization is enabled.
    X_train, Y_train = prepare_samples(possession_indices)

    print("\nTraining final models on all data")
    print("X_train shape:", X_train.shape)
    print("Y_train shape:", Y_train.shape)
    print("Training positives:", np.sum(Y_train == 1))
    print("Training negatives:", np.sum(Y_train == 0))

    if len(np.unique(Y_train)) < 2:
        raise ValueError(
            "Data contains only one training class; "
            "the models require positive and negative samples."
        )

    final_model = create_mlp_pipeline()
    final_model.fit(X_train, Y_train)

    final_rf_model = create_random_forest_pipeline()
    final_rf_model.fit(X_train, Y_train)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    joblib.dump(final_model, MODEL_PATH, compress=3)
    joblib.dump(final_rf_model, RF_MODEL_PATH, compress=3)

    print(f"Final MLP model saved to: {MODEL_PATH}")
    print(f"Final Random Forest model saved to: {RF_MODEL_PATH}")



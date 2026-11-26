# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import joblib
import glob
import re
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_curve, roc_auc_score)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GroupKFold, GridSearchCV
from functools import lru_cache

hyperparameter_optimization = False  # Set to True to optimize and train a final model.
trim_possessions_to_fully_assigned = False  # Set to False to disable possession trimming.
input_pattern = "event_{}_labeled.csv"

MODEL_PATH = os.path.join("models", "defensive_assignment_mlp.joblib")

LEFT_HOOP = (5.25, 25.0)
RIGHT_HOOP = (88.75, 25.0)
COURT_SIZE_X = 94
COURT_SIZE_Y = 50

# Shared MLP settings for every cross-validation fold and the final model.
# Keep these parameters in one place to ensure both use the same configuration.
MLP_PARAMETERS = {
    "hidden_layer_sizes": (8, 2),
    "activation": "relu",
    "solver": "adam",
    "alpha": 0.012,
    "learning_rate_init": 0.0005,
    "max_iter": 1000,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 20,
    "random_state": 17,
}


def create_mlp_pipeline():
    """Create the preprocessing and MLP pipeline using shared parameters."""
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        MLPClassifier(**MLP_PARAMETERS)
    )


def remove_conflicting_labels(event_data):
    """Exclude overlapping frames and assignments with conflicting labels."""
    player_rows = []

    for event, df in event_data.items():
        if "game_id" not in df or df["game_id"].isna().any():
            raise ValueError(f"Event {event} needs a game ID to check overlapping labels.")
        players = df[df["player_id"] != -1].copy()
        players["event_file"] = event
        players["is_defender"] = players["is_defender"].astype(str).str.lower().isin(["true", "1", "yes"])
        players["guards_player_id"] = pd.to_numeric(players["guards_player_id"], errors="coerce").fillna(-1).astype(int)

        # Ignore incomplete frames when comparing roles. A frame with an extra
        # defender can still show a conflict with another event's labels.
        frame = players.groupby(["game_id", "quarter", "game_clock"])
        complete = (frame["player_id"].transform("size").eq(10)
                    & frame["player_id"].transform("nunique").eq(10)
                    & frame["is_defender"].transform("sum").ge(5))
        player_rows.append(players.loc[complete])

    players = pd.concat(player_rows, ignore_index=True)
    if players.empty:
        return event_data

    # Match all player positions, since the game clock can stop between frames.
    frame_key = ["event_file", "game_id", "quarter", "game_clock"]
    players["position"] = (players["player_id"].astype(str) + "," + players["x_loc"].astype(str)
                           + "," + players["y_loc"].astype(str))
    frame_positions = players.sort_values("player_id").groupby(frame_key)["position"].agg("|".join)
    players = players.merge(frame_positions.rename("frame_positions"), on=frame_key)
    player_key = ["game_id", "quarter", "game_clock", "frame_positions", "player_id"]
    grouped = players.groupby(player_key)
    role_counts = grouped["is_defender"].nunique()
    event_counts = grouped["event_file"].nunique()
    role_conflicts = role_counts[(role_counts > 1) & (event_counts > 1)].index
    conflict_roles = players.set_index(player_key).loc[lambda df: df.index.isin(role_conflicts)].reset_index()
    role_frame_keys = ["event_file", "game_id", "quarter", "game_clock"]
    role_frames = pd.MultiIndex.from_frame(conflict_roles[role_frame_keys].drop_duplicates())

    assigned = players[players["is_defender"] & (players["guards_player_id"] > 0)]
    grouped = assigned.groupby(player_key)
    label_counts = grouped["guards_player_id"].nunique()
    event_counts = grouped["event_file"].nunique()
    label_conflicts = label_counts[(label_counts > 1) & (event_counts > 1)].index
    conflict_labels = assigned.set_index(player_key).loc[lambda df: df.index.isin(label_conflicts)].reset_index()
    label_keys = role_frame_keys + ["player_id"]
    conflicting_assignments = pd.MultiIndex.from_frame(conflict_labels[label_keys].drop_duplicates())

    cleaned_data = {}
    removed_frames = 0
    removed_assignments = 0
    for event, df in event_data.items():
        df = df.copy()
        df["event_file"] = event
        bad_frames = pd.MultiIndex.from_frame(df[role_frame_keys]).isin(role_frames)
        bad_assignments = pd.MultiIndex.from_frame(df[label_keys]).isin(conflicting_assignments)
        removed_frames += df.loc[bad_frames, role_frame_keys].drop_duplicates().shape[0]
        removed_assignments += int(np.sum(bad_assignments & ~bad_frames))
        df.loc[bad_assignments, "guards_player_id"] = -1
        df["conflicting_defender_roles"] = bad_frames
        cleaned_data[event] = df.drop(columns="event_file")

    print(f"Excluded {removed_frames} event frames with conflicting defender roles")
    print(f"Excluded {removed_assignments} conflicting defender assignments")
    return cleaned_data


def create_possession_input_and_label_data(df, event=None, gap_threshold=0.12):
    """
    Split an event into possessions and create one input-data dictionary
    per possession.

    Parameters
    ----------
    df : pd.DataFrame
        Tracking data for one event.
    event : int, optional
        Event identifier.
    gap_threshold : float
        Maximum allowed time difference between consecutive frames
        before a new tracking block is created.

    Returns
    -------
    possessions : list of dict
        One dictionary per possession containing:

        defense_xy:    (T, 5, 2)
        offense_xy:    (T, 5, 2)
        ball_xyz:      (T, 3)
        defender_ids:  (5,)
        offensive_ids: (5,)
        time:          (T,)
        game_clock:    (T,)
        shot_clock:    (T,)
        block_id:      (T,)

    ground_truths : list of numpy arrays
        One array has the following format:
        (T, 5)

    """

    df = df.copy()

    # ------------------------------------------------------------
    # 1. Prepare data
    # ------------------------------------------------------------

    df["is_defender"] = (df["is_defender"].astype(str).str.lower().isin(["true", "1", "yes"]))

    df["player_id"] = pd.to_numeric(df["player_id"], errors="coerce")
    df["game_clock"] = pd.to_numeric(df["game_clock"], errors="coerce")
    df["shot_clock"] = pd.to_numeric(df["shot_clock"], errors="coerce")

    # Separate player tracking data and ball tracking data.
    players = df[df["player_id"] != -1].copy()
    ball = df[df["player_id"] == -1].copy()

    # ------------------------------------------------------------
    # 2. Create individual frames
    # ------------------------------------------------------------

    # A frame is identified by quarter and game_clock.
    frame_groups = {}
    for (quarter, game_clock), frame in df.groupby(["quarter", "game_clock"], sort=False):
        frame_groups[(quarter, game_clock)] = frame.copy()

    # Sort chronologically: quarter ascending, game clock descending.
    frame_keys = sorted(frame_groups.keys(),key=lambda x: (x[0], -x[1]))
    frames = [frame_groups[key] for key in frame_keys]
    if not frames:
        return []

    # ------------------------------------------------------------
    # 3. Detect possession changes
    # ------------------------------------------------------------

    def detect_possession_change(previous_frame, current_frame):
        # Exclude the ball row before comparing player IDs and defender labels.
        previous_frame = previous_frame[previous_frame["player_id"] != -1]
        current_frame = current_frame[current_frame["player_id"] != -1]

        previous_labels = previous_frame.set_index("player_id")["is_defender"]
        current_labels = current_frame.set_index("player_id")["is_defender"]

        # Compare only players present in both frames.
        common_ids = previous_labels.index.intersection(current_labels.index)

        if len(common_ids) == 0:
            return False

        previous_common = previous_labels.loc[common_ids]
        current_common = current_labels.loc[common_ids]

        # A possession change occurs when a player's defender/offense
        # classification changes.
        return not previous_common.equals(current_common)

    # Split possessions at role changes and at frames with conflicting roles.
    possession_segments = []
    current_segment = []

    for current_frame in frames:
        if "conflicting_defender_roles" in current_frame and current_frame["conflicting_defender_roles"].iloc[0]:
            if current_segment:
                possession_segments.append(current_segment)
                current_segment = []
            continue

        if current_segment:
            previous_frame = current_segment[-1]
            quarter_changed = previous_frame["quarter"].iloc[0] != current_frame["quarter"].iloc[0]
            possession_changed = detect_possession_change(previous_frame, current_frame)
            if quarter_changed or possession_changed:
                possession_segments.append(current_segment)
                current_segment = []

        current_segment.append(current_frame)

    if current_segment:
        possession_segments.append(current_segment)

    # ------------------------------------------------------------
    # 4. Create input data and ground truth for each possession
    # ------------------------------------------------------------

    possessions = []
    ground_truths = []

    for possession_index, segment in enumerate(possession_segments):

        # Keep only frames containing exactly ten players:
        # five defenders and five offensive players.
        # Ball observations are ignored for this check, so a missing ball is okay.
        valid_segment = []

        for frame in segment:
            players_in_frame = frame[frame["player_id"] != -1]
            frame_defenders = players_in_frame[players_in_frame["is_defender"]]
            frame_offense = players_in_frame[~players_in_frame["is_defender"]]

            if (len(players_in_frame) == 10 and players_in_frame["player_id"].nunique() == 10 and len(frame_defenders) == 5 and len(frame_offense) == 5):
                valid_segment.append(frame)

        # Skip possessions that contain no valid ten-player frames.
        if not valid_segment:
            continue

        segment = valid_segment

        # Use the first valid frame to establish player ordering.
        first_frame = segment[0]
        first_frame = first_frame[first_frame["player_id"] != -1]

        defenders = first_frame[first_frame["is_defender"]].copy()
        offense = first_frame[~first_frame["is_defender"]].copy()

        defender_ids = np.sort(defenders["player_id"].to_numpy(dtype=int))
        offensive_ids = np.sort(offense["player_id"].to_numpy(dtype=int))

        # Every valid frame must contain five players per team.
        if len(defender_ids) != 5 or len(offensive_ids) != 5:
            raise ValueError(
                f"Event {event}, possession {possession_index}: "
                f"Expected 5 defenders and 5 offensive players, "
                f"found {len(defender_ids)} and {len(offensive_ids)}."
            )

        # --------------------------------------------------------
        # Initialize arrays
        # --------------------------------------------------------

        T = len(segment)

        defense_xy = np.full((T, 5, 2), np.nan, dtype=float)
        offense_xy = np.full((T, 5, 2), np.nan, dtype=float)
        ball_xyz = np.full((T, 3), np.nan, dtype=float)

        game_clock_array = np.full(T, np.nan, dtype=float)
        shot_clock_array = np.full(T, np.nan, dtype=float)

        time_array = np.zeros(T, dtype=float)
        block_id_array = np.zeros(T, dtype=int)

        ground_truth = np.full((T, 5), -1, dtype=int)

        # --------------------------------------------------------
        # 5. Extract frame-level information
        # --------------------------------------------------------

        for t, frame in enumerate(segment):

            frame = frame.copy()

            # Extract defenders and offensive players.
            frame_defenders = frame[(frame["is_defender"]) & (frame["player_id"] != -1)].set_index("player_id")
            frame_offense = frame[(~frame["is_defender"]) & (frame["player_id"] != -1)].set_index("player_id")

            # Ensure that player identities and roles remain
            # consistent throughout the possession.
            if (set(frame_defenders.index) != set(defender_ids) or set(frame_offense.index) != set(offensive_ids)):
                raise ValueError(f"Event {event}, possession {possession_index} frame {t}: Player identities or defensive roles changed within the possession.")

            # Extract coordinates and ground-truth labels in the fixed defender ID order.
            defense_xy[t] = frame_defenders.loc[defender_ids, ["x_loc", "y_loc"]].to_numpy(dtype=float)
            offense_xy[t] = frame_offense.loc[offensive_ids, ["x_loc", "y_loc"]].to_numpy(dtype=float)

            ground_truth[t] = (
                pd.to_numeric(frame_defenders.loc[defender_ids, "guards_player_id"], errors="coerce")
                .fillna(-1)
                .to_numpy(dtype=int)
            )

            # Extract ball position and height.
            ball_rows = frame[frame["player_id"] == -1]

            if not ball_rows.empty:

                ball_row = ball_rows.iloc[0]

                ball_xyz[t] = [
                    ball_row["x_loc"],
                    ball_row["y_loc"],
                    ball_row["radius"]
                ]

            # Extract clocks.
            game_clock_array[t] = frame["game_clock"].iloc[0]
            shot_clock_array[t] = frame["shot_clock"].iloc[0]

            # ----------------------------------------------------
            # Calculate elapsed time and tracking blocks
            # ----------------------------------------------------

            # ----------------------------------------------------
            # Calculate elapsed time and tracking blocks
            # ----------------------------------------------------

            if t > 0:

                previous_clock = game_clock_array[t - 1]
                current_clock = game_clock_array[t]

                dt = previous_clock - current_clock

                if dt < 0:
                    raise ValueError(
                        f"Unexpected game-clock increase in "
                        f"event {event}, possession {possession_index}."
                    )

                time_array[t] = time_array[t - 1] + dt

            # Assign block ID based on elapsed time.
            block_id_array[t] = int(np.floor(time_array[t] / gap_threshold))

        # --------------------------------------------------------
        # 6. Store possession
        # --------------------------------------------------------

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


def infer_defended_hoop(defense_xy, offense_xy):
    hoops = [LEFT_HOOP, RIGHT_HOOP]
    relative_distances = []

    for hoop_xy in hoops:
        hoop_x = hoop_xy[0]

        # absolute x-distances from the hoop per team for all frames
        defender_dist = np.abs(defense_xy[:, :, 0] - hoop_x)
        offense_dist = np.abs(offense_xy[:, :, 0] - hoop_x)

        # mean absolute x-distance per team overall frames and players
        mean_defender_dist = np.nanmean(defender_dist)
        mean_offense_dist = np.nanmean(offense_dist)

        # difference between defender and offensive distance
        relative_distances.append(mean_defender_dist - mean_offense_dist)

    if not np.isfinite(relative_distances).all():
        raise ValueError("Could not infer the defended hoop.")

    # choose the hoop where the average absolute x-distance of the defense is smallest (smaller) compared to the value of the offense
    defended_hoop_index = np.argmin(relative_distances)
    hoop_xy = np.asarray(hoops[defended_hoop_index], dtype=float)

    return hoop_xy


def predict_defender_location(offense_xy, ball_xy, hoop_xy):
    offense_xy = np.asarray(offense_xy, dtype=float)
    hoop_xy = np.asarray(hoop_xy, dtype=float)

    if ball_xy is not None:
        ball_xy = np.asarray(ball_xy, dtype=float)
        return 0.62 * offense_xy + 0.11 * ball_xy + 0.27 * hoop_xy

    # Ball missing: omit its contribution and renormalize weights.
    return (0.62 * offense_xy + 0.27 * hoop_xy) / 0.89


def predict_baseline_ideal_defender_location(possession):
    """
    Predict which offensive player each defender guards,
    independently for every frame.

    Returns an array of shape (T, 5).
    """

    defense_xy = possession["defense_xy"]
    offense_xy = possession["offense_xy"]
    ball_xyz = possession["ball_xyz"]

    defender_ids = possession["defender_ids"]
    offensive_ids = possession["offensive_ids"]

    T = defense_xy.shape[0]

    if T == 0:
        return np.empty((0, 5), dtype=int)

    # ------------------------------------------------------------
    # 1. Infer the defended hoop
    # ------------------------------------------------------------

    hoop_xy = infer_defended_hoop(defense_xy, offense_xy)

    # ------------------------------------------------------------
    # 2. Predict assignments for every frame
    # ------------------------------------------------------------

    prediction = np.full((T, 5), -1, dtype=int)

    for t in range(T):

        current_defense_xy = defense_xy[t]
        current_offense_xy = offense_xy[t]

        if not np.isfinite(current_defense_xy).all() or not np.isfinite(current_offense_xy).all():
            continue

        current_ball_xy = ball_xyz[t, :2]

        if not np.isfinite(current_ball_xy).all():
            current_ball_xy = None

        predicted_xy = np.array([predict_defender_location(offensive_player_xy, current_ball_xy, hoop_xy) for offensive_player_xy in current_offense_xy])

        # Cost matrix: Euclidean distance between every defender and every ideal defender location
        # Broadcast to (5, 5, 2) arrays and calculate the Euclidean distance
        cost_matrix = np.linalg.norm(current_defense_xy[:, None, :] - predicted_xy[None, :, :], axis=2)

        defender_indices, offense_indices = linear_sum_assignment(cost_matrix)

        for di, oi in zip(defender_indices, offense_indices):
            prediction[t, di] = offensive_ids[oi]

    return prediction


def predict_baseline_closest_offensive_player(possession):
    """
    Predicts defender assignments by assigning each defender to the
    closest offensive player, minimizing the total distance across
    all defender-offensive player pairs.

    Returns:
        np.ndarray: Predicted offensive player IDs for each defender,
                    shape (T, 5).
    """
    defense_xy = possession["defense_xy"]
    offense_xy = possession["offense_xy"]
    offense_ids = possession["offensive_ids"]

    T = defense_xy.shape[0]
    n_defenders = defense_xy.shape[1]
    n_offense = offense_xy.shape[1]

    predictions = np.full((T, n_defenders), -1, dtype=int)

    for t in range(T):
        defenders = defense_xy[t]
        offense = offense_xy[t]

        # Skip frames containing invalid coordinates
        if not np.isfinite(defenders).all() or not np.isfinite(offense).all():
            continue

        # Cost matrix: Euclidean distance between every defender and every offensive player
        # Broadcast to (5, 5, 2) arrays and calculate the Euclidean distance
        cost_matrix = np.linalg.norm(defenders[:, None, :] - offense[None, :, :],axis=2)

        # Find the assignment minimizing total distance
        defender_indices, offense_indices = linear_sum_assignment(cost_matrix)

        # Store the assigned offensive player IDs
        predictions[t, defender_indices] = np.asarray(offense_ids)[offense_indices]

    return predictions


@lru_cache(maxsize=1)
def load_trained_model():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"No trained MLP model found at: {MODEL_PATH}. "
            "Please train and save a model first."
        )

    print(f"Loading trained MLP model from: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def predict(possession):
    """
    Loads a model and predicts defender assignments by performing an ML regression on several features

    Returns:
        np.ndarray: Predicted offensive player IDs for each defender,
                    shape (T, 5).
    """

    model = load_trained_model()
    predictions = predict_ml_model(possession, model, force_assignment=True)

    return predictions


def predict_ml_model(possession, model, threshold=0.5, force_assignment=False):
    """
    Predict defensive assignments for every frame in a possession.

    Constraints:
        - Each defender can guard at most one offensive player.
        - Multiple defenders may guard the same offensive player.
        - A defender can remain unassigned (-1).

    Parameters
    ----------
    possession : dict
        Possession data containing defender_ids and offensive_ids.
    model : trained sklearn model
        MLP model (or sklearn Pipeline).
    threshold : float
        Minimum probability required to make an assignment when force_assignment=False.
    force_assignment : bool, default=False
        If True, always assign each defender the offensive player with the highest
        predicted probability, even when that probability is below threshold.

    Returns
    -------
    predictions : ndarray, shape (T, 5)
        Predicted offensive player ID for each defender.
        -1 indicates no assignment.
    """

    features = create_features(possession)

    # Earlier model versions use the same leading features.
    trained_feature_count = getattr(model, "n_features_in_", features.shape[-1])
    if trained_feature_count in (11, 13, 15, 16):
        features = features[..., :trained_feature_count]

    T = features.shape[0]

    defender_ids = possession["defender_ids"]
    offensive_ids = possession["offensive_ids"]

    predictions = np.full((T, 5), -1, dtype=int)

    for t in range(T):

        # Features for this frame: (5 defenders, 5 offensive players, features)
        frame_features = features[t]

        # Predict matchup probabilities
        probabilities = model.predict_proba(
            frame_features.reshape(-1, frame_features.shape[-1])
        )[:, 1].reshape(5, 5)

        # Select the most likely offensive player independently
        # for each defender.
        best_indices = np.argmax(probabilities, axis=1)

        for d in range(5):

            best_offensive_index = best_indices[d]
            best_probability = probabilities[d, best_offensive_index]

            if force_assignment or best_probability >= threshold:
                predictions[t, d] = offensive_ids[best_offensive_index]
            else:
                predictions[t, d] = -1

    return predictions


def create_features(possession):
    """Create features for each defender and offensive player.

    The first 11 features are the original spatial and temporal features.
    The six new features are:
        11: defender-to-offensive-player distance
        12: defender-to-ideal-location distance
        13: defender's distance rank for this offensive player
        14: offensive player's distance rank for this defender
        15: two or more defenders within five feet of the offensive player
        16: two or more defenders within one foot of the offensive player

    Distances are in feet. A rank of 1 means closest.
    Returns an array with shape (T, 5, 5, 17).
    """
    spatial_features = create_spatial_features(possession)
    temporal_features = create_temporal_features(possession)

    T = spatial_features.shape[0]
    n_defenders = spatial_features.shape[1]
    n_offense = spatial_features.shape[2]
    new_features = np.full((T, n_defenders, n_offense, 6), np.nan)

    for t in range(T):
        # Convert the normalized x and y distances back to feet.
        x_distance = spatial_features[t, :, :, 0] * COURT_SIZE_X
        y_distance = spatial_features[t, :, :, 1] * COURT_SIZE_Y
        distances = np.hypot(x_distance, y_distance)

        for o in range(n_offense):
            defender_distances = distances[:, o]
            all_defenders_known = np.isfinite(defender_distances).all()
            within_five_feet = np.sum(defender_distances <= 5)
            within_one_foot = np.sum(defender_distances <= 1)

            # Leave a flag as NaN if a missing position could change the answer.
            if within_five_feet >= 2:
                new_features[t, :, o, 4] = 1
            elif all_defenders_known:
                new_features[t, :, o, 4] = 0

            if within_one_foot >= 2:
                new_features[t, :, o, 5] = 1
            elif all_defenders_known:
                new_features[t, :, o, 5] = 0

            for d in range(n_defenders):
                distance = distances[d, o]
                new_features[t, d, o, 0] = distance

                ideal_x = spatial_features[t, d, o, 2] * COURT_SIZE_X
                ideal_y = spatial_features[t, d, o, 3] * COURT_SIZE_Y
                new_features[t, d, o, 1] = np.hypot(ideal_x, ideal_y)

                if np.isfinite(distance):
                    # Players at the same distance receive the same rank.
                    new_features[t, d, o, 2] = 1 + np.sum(defender_distances < distance)
                    new_features[t, d, o, 3] = 1 + np.sum(distances[d, :] < distance)

    return np.concatenate((spatial_features, temporal_features, new_features), axis=3)


def create_spatial_features(possession):
    """
    Creates spatial features for every defender-offensive player pair.

    Returns:
        np.ndarray: Spatial features for every defender-offensive player pair,
                    shape (T, 5, 5, 8).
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

    features = np.zeros((T, n_defenders, n_offense, 8), dtype=float)

    for t in range(T):
        current_ball_xy = ball_xyz[t, :2]

        if not np.isfinite(current_ball_xy).all():
            current_ball_xy = None

        for d in range(n_defenders):
            for o in range(n_offense):

                # Defender-to-offensive-player distance
                rel_dis_D_O_X = defended_hoop_coeff * (defense_xy[t, d, 0] - offense_xy[t, o, 0]) / COURT_SIZE_X
                rel_dis_D_O_Y = (defense_xy[t, d, 1] - offense_xy[t, o, 1]) / COURT_SIZE_Y

                # Defender-to-ideal-location distance
                ideal_defender_location = predict_defender_location(offense_xy[t, o, :], current_ball_xy, hoop_xy)
                rel_dis_D_I_X = defended_hoop_coeff * (defense_xy[t, d, 0] - ideal_defender_location[0]) / COURT_SIZE_X
                rel_dis_D_I_Y = (defense_xy[t, d, 1] - ideal_defender_location[1]) / COURT_SIZE_Y

                # Defender-to-ball distance
                if np.isfinite(ball_xyz[t, :2]).all():
                    rel_dis_D_B_X = defended_hoop_coeff * (defense_xy[t, d, 0] - ball_xyz[t, 0]) / COURT_SIZE_X
                    rel_dis_D_B_Y = (defense_xy[t, d, 1] - ball_xyz[t, 1]) / COURT_SIZE_Y
                else:
                    # Ball position unavailable: assign large normalized distances.
                    rel_dis_D_B_X = 1.0
                    rel_dis_D_B_Y = 1.0

                # Defender-to-defended-hoop distance
                rel_dis_D_H_X = defended_hoop_coeff * (defense_xy[t, d, 0] - hoop_xy[0]) / COURT_SIZE_X
                rel_dis_D_H_Y = (defense_xy[t, d, 1] - hoop_xy[1]) / COURT_SIZE_Y

                # Store features
                features[t, d, o, 0] = rel_dis_D_O_X
                features[t, d, o, 1] = rel_dis_D_O_Y
                features[t, d, o, 2] = rel_dis_D_I_X
                features[t, d, o, 3] = rel_dis_D_I_Y
                features[t, d, o, 4] = rel_dis_D_B_X
                features[t, d, o, 5] = rel_dis_D_B_Y
                features[t, d, o, 6] = rel_dis_D_H_X
                features[t, d, o, 7] = rel_dis_D_H_Y

    return features


def create_temporal_features(possession):
    """
    Creates temporal features for every defender-offensive player pair.

    Feature order:
        0: normalized velocity cross-correlation
        1: normalized acceleration cross-correlation
        2: normalized time

    The offensive player's motion is compared with the defender's motion
    0.4 seconds (10 frames) later. A centered 4-second window is used at
    each timestep and clipped at possession boundaries.

    Returns:
        np.ndarray: Temporal features for every defender-offensive player pair,
                    shape (T, 5, 5, 3).
    """

    defense_xy = np.asarray(possession["defense_xy"], dtype=float)
    offense_xy = np.asarray(possession["offense_xy"], dtype=float)

    T = defense_xy.shape[0]
    n_defenders = defense_xy.shape[1]
    n_offense = offense_xy.shape[1]

    dt = 0.04
    lag_frames = int(round(0.4 / dt))       # 10 frames
    window_frames = int(round(4.0 / dt))    # 100 frames

    cross_correlation_features = np.zeros((T, n_defenders, n_offense, 2), dtype=float)

    def calculate_motion_vectors(player_xy):
        """Calculate smoothed 2D velocity and acceleration vectors."""
        velocity = np.zeros_like(player_xy, dtype=float)
        acceleration = np.zeros_like(player_xy, dtype=float)

        if T == 0:
            return velocity, acceleration

        for p in range(player_xy.shape[1]):
            x = player_xy[:, p, 0]
            y = player_xy[:, p, 1]

            # Savitzky-Golay derivatives need at least three samples.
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
        """
        Compare x(t) with y(t + lag_frames) in a local 4-second window.

        x is the offensive player's motion; y is the defender's motion.
        The overlap is shortened naturally at possession boundaries.
        """
        half_window = window_frames // 2
        start = max(0, timestep - half_window)
        end = min(T, timestep + (window_frames - half_window))

        # Keep the specified positive lag: the defender is observed later.
        if end - start <= lag_frames:
            return 0.0

        x_segment = x[start:end - lag_frames]
        y_segment = y[start + lag_frames:end]

        # Ignore any samples whose motion vectors are not fully finite.
        valid = np.isfinite(x_segment).all(axis=1) & np.isfinite(y_segment).all(axis=1)
        x_segment = x_segment[valid]
        y_segment = y_segment[valid]

        if len(x_segment) == 0:
            return 0.0

        numerator = np.sum(x_segment * y_segment)
        denominator = np.linalg.norm(x_segment) * np.linalg.norm(y_segment)

        # Return a finite value at every timestep, including zero-motion cases.
        if not np.isfinite(denominator) or denominator <= 0:
            return 0.0

        return float(numerator / denominator)

    velocity_defense, acceleration_defense = calculate_motion_vectors(defense_xy)
    velocity_offense, acceleration_offense = calculate_motion_vectors(offense_xy)

    for t in range(T):
        for d in range(n_defenders):
            for o in range(n_offense):
                cross_correlation_features[t, d, o, 0] = normalized_fixed_lag_correlation(velocity_offense[:, o, :], velocity_defense[:, d, :], t)
                cross_correlation_features[t, d, o, 1] = normalized_fixed_lag_correlation(acceleration_offense[:, o, :], acceleration_defense[:, d, :], t)

    time = possession["time"]

    # Normalize time to [0, 1].
    time_min = np.min(time)
    time_max = np.max(time)

    if time_max > time_min:
        normalized_time = (time - time_min) / (time_max - time_min)
    else:
        normalized_time = np.zeros_like(time)

    # Append normalized time as an additional feature.
    time_feature = np.broadcast_to(normalized_time[:, None, None, None], (len(time), 5, 5, 1))
    temporal_features = np.concatenate((cross_correlation_features, time_feature), axis=3)

    return temporal_features


def evaluate_possession(prediction, ground_truth):
    if prediction.shape != ground_truth.shape:
        raise ValueError(f"Shape of prediction data {prediction.shape} is not equal to shape of ground truth data {ground_truth.shape}.")

    known = ground_truth != -1
    if not np.any(known):
        return np.nan
    return np.mean(prediction[known] == ground_truth[known])


def trim_possession_to_fully_assigned(possession, ground_truth):
    """
    Trim only the beginning and end of a possession.

    Keep the interval from the first frame where all defenders have
    an assigned offensive player to the last such frame.

    Invalid frames inside this interval are retained.
    """

    # True if all five defenders have an assignment in this frame.
    fully_assigned = np.all(ground_truth != -1, axis=1)

    valid_indices = np.flatnonzero(fully_assigned)

    # Discard possessions without any fully assigned frame.
    if len(valid_indices) == 0:
        return None, None

    start = valid_indices[0]
    end = valid_indices[-1] + 1  # End index is exclusive.

    # Copy the possession dictionary and trim all frame-dependent arrays.
    trimmed_possession = possession.copy()

    frame_keys = [
        "defense_xy",
        "offense_xy",
        "ball_xyz",
        "time",
        "game_clock",
        "shot_clock",
        "block_id"
    ]

    for key in frame_keys:
        trimmed_possession[key] = possession[key][start:end].copy()

    trimmed_ground_truth = ground_truth[start:end].copy()

    return trimmed_possession, trimmed_ground_truth


if __name__ == "__main__":

    # ---------------------------------------------------------
    # 1. Load labeled data for all events
    # ---------------------------------------------------------

    event_data = {}

    search_pattern = os.path.join("data", input_pattern.format("*"))
    matching_files = sorted(glob.glob(search_pattern))

    event_pattern_regex = re.compile("^" + re.escape(input_pattern).replace(r"\{\}", r"(\d+)") + "$")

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

    event_data = remove_conflicting_labels(event_data)

    possession_data = []
    ground_truth_data = []

    accuracy_scores_ideal_defender_location = []
    accuracy_scores_closest_offensive_player = []

    for event, df in event_data.items():

        if df.empty:
            continue

        possessions, ground_truths = create_possession_input_and_label_data(
            df, event=event, gap_threshold=0.12
        )

        discarded_possessions = 0

        for possession, ground_truth in zip(possessions, ground_truths):

            if trim_possessions_to_fully_assigned:
                possession_to_add, ground_truth_to_add = (trim_possession_to_fully_assigned(possession, ground_truth))

                # Skip possessions without any fully assigned frame.
                if possession_to_add is None:
                    discarded_possessions += 1
                    continue
            else:
                # Keep the complete original possession without trimming.
                possession_to_add = possession
                ground_truth_to_add = ground_truth

            possession_data.append(possession_to_add)
            ground_truth_data.append(ground_truth_to_add)

        if trim_possessions_to_fully_assigned:
            print(f"Event {event}: {len(possessions)} original possessions, {discarded_possessions} discarded by trimming")
        else:
            print(f"Event {event}: {len(possessions)} possessions retained without trimming")

    # ---------------------------------------------------------
    # 2. Validate retained possessions and ground truths
    # ---------------------------------------------------------

    if len(possession_data) != len(ground_truth_data):
        raise ValueError("Possession and ground truth do not have the same length")

    n_splits = 5

    if len(possession_data) < n_splits:
        raise ValueError(f"At least {n_splits} retained possessions are required for {n_splits}-fold cross-validation; found {len(possession_data)}.")

    # ---------------------------------------------------------
    # 3. Prepare samples for cross-validation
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
                raise ValueError(f"Unexpected ground truth shape in possession {i}: {ground_truth.shape}")

            features = features.copy()
            features[~np.isfinite(features)] = np.nan
            features = features.reshape(T, 5, 5, num_features)

            labels = np.zeros((T, 5, 5), dtype=int)
            offensive_ids = possession["offensive_ids"]
            known = np.isin(ground_truth, offensive_ids)
            if not np.any(known):
                continue

            for t in range(T):
                for d in range(5):
                    guarded_player_id = ground_truth[t, d]
                    if guarded_player_id == -1:
                        continue

                    offensive_player_indices = np.where(offensive_ids == guarded_player_id)[0]
                    if len(offensive_player_indices) == 1:
                        labels[t, d, offensive_player_indices[0]] = 1
                    elif len(offensive_player_indices) > 1:
                        raise ValueError(f"Duplicate offensive player ID {guarded_player_id} in possession {i}")

            input_data.append(features[known])
            output_data.append(labels[known])

        if not input_data:
            raise ValueError("No known defender assignments are available for training.")

        X = np.concatenate(input_data, axis=0)
        Y = np.concatenate(output_data, axis=0)
        return X.reshape(-1, X.shape[-1]), Y.reshape(-1)

    # ---------------------------------------------------------
    # 4. Five-fold cross-validation
    # ---------------------------------------------------------

    threshold = 0.5
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

    if len(possession_data) < n_splits:
        raise ValueError(f"At least {n_splits} possessions are required for {n_splits}-fold cross-validation.")

    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=17)

    all_y_true_binary = []
    all_y_pred_binary = []
    all_y_score_binary = []  # Out-of-fold probabilities for ROC/AUC
    correct_predictions_ml = 0
    total_predictions_ml = 0
    correct_predictions_ideal = 0
    total_predictions_ideal = 0
    correct_predictions_closest = 0
    total_predictions_closest = 0

    threshold_results = { value: {"y_true": [], "y_pred": []} for value in thresholds }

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

        # Fit a new preprocessing/model pipeline using this fold's training data only.
        # The same MLP parameters are used for every fold and for the final model.
        model = create_mlp_pipeline()
        model.fit(X_train, Y_train)

        fold_correct_ml = 0
        fold_total_ml = 0
        fold_correct_ideal = 0
        fold_total_ideal = 0
        fold_correct_closest = 0
        fold_total_closest = 0
        fold_y_true = []
        fold_y_pred = []
        fold_y_score = []
        fold_threshold_data = {
            value: {"y_true": [], "y_pred": []}
            for value in thresholds
        }

        # The ML model and both baselines are evaluated on the same held-out possessions.
        for i in test_indices:
            possession = possession_data[i]
            ground_truth = ground_truth_data[i]
            offensive_ids = possession["offensive_ids"]
            known = np.isin(ground_truth, offensive_ids)
            if not np.any(known):
                continue
            known_pairs = np.broadcast_to(known[:, :, None], (len(ground_truth), 5, 5))

            # Evaluation always assigns exactly one offensive player to each defender:
            # choose the highest-probability matchup, regardless of the threshold.
            predictions = predict_ml_model(possession, model, threshold=threshold, force_assignment=True)
            correct_predictions_ml += np.sum(predictions[known] == ground_truth[known])
            total_predictions_ml += np.sum(known)

            fold_correct_ml += np.sum(predictions[known] == ground_truth[known])
            fold_total_ml += np.sum(known)

            prediction_ideal = predict_baseline_ideal_defender_location(possession)
            prediction_closest = predict_baseline_closest_offensive_player(possession)

            correct_predictions_ideal += np.sum(prediction_ideal[known] == ground_truth[known])
            total_predictions_ideal += np.sum(known)

            correct_predictions_closest += np.sum(prediction_closest[known] == ground_truth[known])
            total_predictions_closest += np.sum(known)

            fold_correct_ideal += np.sum(prediction_ideal[known] == ground_truth[known])
            fold_total_ideal += np.sum(known)

            fold_correct_closest += np.sum(prediction_closest[known] == ground_truth[known])
            fold_total_closest += np.sum(known)

            T = ground_truth.shape[0]
            offensive_ids = possession["offensive_ids"]
            offensive_id_to_index = {player_id: j for j, player_id in enumerate(offensive_ids)}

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

            fold_y_true.append(y_true_binary[known_pairs])
            fold_y_pred.append(y_pred_binary[known_pairs])

            # Continuous probabilities from this fold's held-out model for ROC/AUC.
            features = create_features(possession)
            features[~np.isfinite(features)] = np.nan
            frame_features = features.reshape(T, 25, features.shape[-1])
            matchup_probabilities = model.predict_proba(
                frame_features.reshape(-1, frame_features.shape[-1])
            )[:, 1]
            fold_y_score.append(matchup_probabilities.reshape(T, 5, 5)[known_pairs])

            for threshold_value in thresholds:
                threshold_predictions = predict_ml_model(
                    possession, model, threshold=threshold_value
                )
                y_threshold_pred = np.zeros((T, 5, 5), dtype=int)

                for t in range(T):
                    for d in range(5):
                        predicted_player_id = threshold_predictions[t, d]
                        if predicted_player_id in offensive_id_to_index:
                            y_threshold_pred[t, d, offensive_id_to_index[predicted_player_id]] = 1

                fold_threshold_data[threshold_value]["y_true"].append(y_true_binary[known_pairs])
                fold_threshold_data[threshold_value]["y_pred"].append(y_threshold_pred[known_pairs])

        if not fold_y_true:
            print("No known defender assignments in this test fold")
            continue

        fold_y_true = np.concatenate(fold_y_true)
        fold_y_pred = np.concatenate(fold_y_pred)
        fold_y_score = np.concatenate(fold_y_score)
        all_y_true_binary.append(fold_y_true)
        all_y_pred_binary.append(fold_y_pred)
        all_y_score_binary.append(fold_y_score)

        for threshold_value in thresholds:
            threshold_results[threshold_value]["y_true"].extend(
                fold_threshold_data[threshold_value]["y_true"]
            )
            threshold_results[threshold_value]["y_pred"].extend(
                fold_threshold_data[threshold_value]["y_pred"]
            )

        print("Fold frame-weighted accuracy:")
        print("Ideal defender location accuracy:", fold_correct_ideal / fold_total_ideal)
        print("Closest offensive player accuracy:", fold_correct_closest / fold_total_closest)
        print("ML model accuracy:", fold_correct_ml / fold_total_ml)
        print("Fold precision:", precision_score(fold_y_true, fold_y_pred, zero_division=0))
        print("Fold recall:", recall_score(fold_y_true, fold_y_pred, zero_division=0))
        print("Fold F1:", f1_score(fold_y_true, fold_y_pred, zero_division=0))

    # ---------------------------------------------------------
    # 5. Overall cross-validation results
    # ---------------------------------------------------------

    if not all_y_true_binary:
        raise ValueError("No known defender assignments are available for scoring.")

    Y_true_assignments = np.concatenate(all_y_true_binary)
    Y_pred_assignments = np.concatenate(all_y_pred_binary)

    print("" + "=" * 20 + " Overall 5-fold CV results " + "=" * 20)
    print("Overall frame-weighted accuracy:")
    print("Ideal defender location baseline:", correct_predictions_ideal / total_predictions_ideal)
    print("Closest offensive player baseline:", correct_predictions_closest / total_predictions_closest)
    print("ML model:", correct_predictions_ml / total_predictions_ml)
    print("Pooled constrained assignment metrics:")
    print("Precision:", precision_score(Y_true_assignments, Y_pred_assignments, zero_division=0))
    print("Recall:", recall_score(Y_true_assignments, Y_pred_assignments, zero_division=0))
    print("F1 score:", f1_score(Y_true_assignments, Y_pred_assignments, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(Y_true_assignments, Y_pred_assignments))
    print("Classification report:")
    print(classification_report(Y_true_assignments, Y_pred_assignments, zero_division=0))

    # ---------------------------------------------------------
    # 6. ROC curve and AUC using pooled out-of-fold probabilities
    # ---------------------------------------------------------

    Y_score_assignments = np.concatenate(all_y_score_binary)

    if len(np.unique(Y_true_assignments)) < 2:
        raise ValueError("ROC/AUC evaluation requires both positive and negative labels.")

    false_positive_rate, true_positive_rate, roc_thresholds = roc_curve(
        Y_true_assignments, Y_score_assignments
    )
    auc_value = roc_auc_score(Y_true_assignments, Y_score_assignments)

    print(f"Out-of-fold ROC AUC: {auc_value:.4f}")

    plt.figure(figsize=(7, 6))
    plt.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"MLP ROC curve (AUC = {auc_value:.4f})"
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
    # 7. Explore probability thresholds across held-out folds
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
    # 8. Train model with all data
    # ---------------------------------------------------------

    X_train, Y_train = prepare_samples(possession_indices)

    print("X_train shape:", X_train.shape)
    print("Y_train shape:", Y_train.shape)
    print("Training positives:", np.sum(Y_train == 1))
    print("Training negatives:", np.sum(Y_train == 0))

    if len(np.unique(Y_train)) < 2:
        raise ValueError(
            f"Data contains only one training class; "
            "the model requires positive and negative samples."
        )

    # Use exactly the same preprocessing and MLP parameters as in cross-validation.
    final_model = create_mlp_pipeline()
    final_model.fit(X_train, Y_train)

    # Save the complete pipeline (imputer, scaler and MLP).
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    joblib.dump(final_model, MODEL_PATH, compress=3)

    print(f"Final MLP model saved to: {MODEL_PATH}")

    # ---------------------------------------------------------
    # 9. Optional hyperparameter optimization for a final model
    # ---------------------------------------------------------
    # This section is independent of the original five-fold CV above.
    # When the flag is False, the original workflow and its results are unchanged.
    # When True, the best configuration is selected using grouped CV over all
    # possessions, and GridSearchCV refits that configuration on all possessions.
    if hyperparameter_optimization:

        print("\n" + "=" * 20 + " Optional hyperparameter optimization " + "=" * 20)

        all_indices = np.arange(len(possession_data))
        X_all, Y_all = prepare_samples(all_indices)

        # Assign every pairwise sample to its source possession so frames from
        # the same possession cannot appear in both sides of an inner-CV split.
        groups_all = np.concatenate([
            np.full(np.sum(np.isin(ground_truth_data[i], possession_data[i]["offensive_ids"])) * 5, i, dtype=int)
            for i in all_indices
        ])

        if len(groups_all) != len(Y_all):
            raise ValueError(
                "The number of possession group labels does not match the training samples."
            )

        if len(np.unique(Y_all)) < 2:
            raise ValueError("Hyperparameter optimization requires positive and negative samples.")

        n_inner_splits = min(3, len(np.unique(groups_all)))
        if n_inner_splits < 2:
            raise ValueError("At least two possessions are required for grouped hyperparameter optimization.")

        optimization_pipeline = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            MLPClassifier(
                activation="relu",
                solver="adam",
                max_iter=2000,
                early_stopping=False,
                n_iter_no_change=20,
                random_state=17
            )
        )

        # 5 architectures x 2 alpha values x 2 learning rates = 20 configurations.
        parameter_grid = {
            "mlpclassifier__hidden_layer_sizes": [
                (16, 4),
                (12, 3),
                (8, 2),
                (16, 8),
                (8, 4)
            ],
            "mlpclassifier__alpha": [0.0001, 0.001],
            "mlpclassifier__learning_rate_init": [0.0005, 0.001]
        }

        grouped_cv = GroupKFold(n_splits=n_inner_splits)

        final_search = GridSearchCV(
            estimator=optimization_pipeline,
            param_grid=parameter_grid,
            scoring="f1",
            cv=grouped_cv,
            refit=True,
            n_jobs=-1,
            verbose=1,
            error_score="raise"
        )

        final_search.fit(X_all, Y_all, groups=groups_all)

        # With refit=True, best_estimator_ is fitted on all available possessions.
        final_model = final_search.best_estimator_

        print("Best grouped-CV F1 score:", final_search.best_score_)
        print("Best hyperparameters:", final_search.best_params_)
        print("Final model has been refitted on all available possessions.")


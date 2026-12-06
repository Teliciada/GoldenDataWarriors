import numpy as np

from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter
from itertools import permutations

LEFT_HOOP = (5.25, 25.0)
RIGHT_HOOP = (88.75, 25.0)

COURT_SIZE_X = 94
COURT_SIZE_Y = 50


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
        relative_distances.append(np.nanmean(defender_dist) - np.nanmean(offense_dist))

    if not np.isfinite(relative_distances).all():
        raise ValueError("Could not infer the defended hoop.")

    return np.asarray(hoops[np.argmin(relative_distances)], dtype=float)


def predict_defender_location(offense_xy, ball_xy, hoop_xy):
    offense_xy = np.asarray(offense_xy, dtype=float)
    hoop_xy = np.asarray(hoop_xy, dtype=float)

    if ball_xy is not None:
        ball_xy = np.asarray(ball_xy, dtype=float)
        return 0.62 * offense_xy + 0.11 * ball_xy + 0.27 * hoop_xy

    return (0.62 * offense_xy + 0.27 * hoop_xy) / 0.89


# =============================================================
# COST MATRIX NORMALIZATION
# =============================================================

def normalize_cost_matrix(cost_matrix):
    cost_matrix = np.asarray(cost_matrix, dtype=float)
    normalized = np.full(cost_matrix.shape, np.nan, dtype=float)
    finite = np.isfinite(cost_matrix)

    if not finite.any():
        return normalized

    minimum = np.min(cost_matrix[finite])
    maximum = np.max(cost_matrix[finite])

    if maximum > minimum:
        normalized[finite] = (cost_matrix[finite] - minimum) / (maximum - minimum)
    else:
        normalized[finite] = 0.0

    return normalized


# =============================================================
# BASELINE PREDICTIONS
# =============================================================

def predict_baseline_ideal_defender_location(tracking):
    defense_xy = tracking["defense_xy"]
    offense_xy = tracking["offense_xy"]
    ball_xyz = tracking["ball_xyz"]
    offensive_ids = tracking["offensive_ids"]

    T = defense_xy.shape[0]
    predictions = np.full((T, 5), -1, dtype=int)
    cost_matrices = np.full((T, 5, 5), np.nan, dtype=float)

    if T == 0:
        return predictions, cost_matrices

    hoop_xy = infer_defended_hoop(defense_xy, offense_xy)

    for t in range(T):
        current_defense_xy = defense_xy[t]
        current_offense_xy = offense_xy[t]

        if not np.isfinite(current_defense_xy).all() or not np.isfinite(current_offense_xy).all():
            continue

        current_ball_xy = ball_xyz[t, :2]
        if not np.isfinite(current_ball_xy).all():
            current_ball_xy = None

        predicted_xy = np.array([predict_defender_location(player_xy, current_ball_xy, hoop_xy) for player_xy in current_offense_xy])
        raw_cost_matrix = np.linalg.norm(current_defense_xy[:, None, :] - predicted_xy[None, :, :], axis=2)

        cost_matrices[t] = normalize_cost_matrix(raw_cost_matrix)

        defender_indices, offense_indices = linear_sum_assignment(raw_cost_matrix)
        predictions[t, defender_indices] = np.asarray(offensive_ids)[offense_indices]

    return predictions, cost_matrices


def predict_baseline_closest_offensive_player(tracking):
    defense_xy = tracking["defense_xy"]
    offense_xy = tracking["offense_xy"]
    offensive_ids = tracking["offensive_ids"]

    T, n_defenders = defense_xy.shape[:2]
    predictions = np.full((T, n_defenders), -1, dtype=int)
    cost_matrices = np.full((T, n_defenders, offense_xy.shape[1]), np.nan, dtype=float)

    for t in range(T):
        defenders = defense_xy[t]
        offense = offense_xy[t]

        if not np.isfinite(defenders).all() or not np.isfinite(offense).all():
            continue

        raw_cost_matrix = np.linalg.norm(defenders[:, None, :] - offense[None, :, :], axis=2)
        cost_matrices[t] = normalize_cost_matrix(raw_cost_matrix)

        defender_indices, offense_indices = linear_sum_assignment(raw_cost_matrix)
        predictions[t, defender_indices] = np.asarray(offensive_ids)[offense_indices]

    return predictions, cost_matrices


# =============================================================
# FEATURE ENGINEERING
# =============================================================

def create_features(tracking):
    spatial_features = create_spatial_features(tracking)
    temporal_features = create_temporal_features(tracking)
    return np.concatenate((spatial_features, temporal_features), axis=3)


def create_spatial_features(tracking):
    defense_xy = tracking["defense_xy"]
    offense_xy = tracking["offense_xy"]
    ball_xyz = tracking["ball_xyz"]

    T = defense_xy.shape[0]
    n_defenders = defense_xy.shape[1]
    n_offense = offense_xy.shape[1]

    hoop_xy = infer_defended_hoop(defense_xy, offense_xy)
    defended_hoop_coeff = 1.0 if hoop_xy[0] == 5.25 else -1.0

    features = np.full((T, n_defenders, n_offense, 14), np.nan, dtype=float)

    for t in range(T):
        current_defense_xy = defense_xy[t]
        current_offense_xy = offense_xy[t]
        current_ball_xy = ball_xyz[t, :2]

        if not np.isfinite(current_ball_xy).all():
            current_ball_xy = None

        if not np.isfinite(current_defense_xy).all() or not np.isfinite(current_offense_xy).all():
            continue

        for d in range(n_defenders):
            for o in range(n_offense):
                rel_dis_D_O_X = defended_hoop_coeff * (current_defense_xy[d, 0] - current_offense_xy[o, 0]) / COURT_SIZE_X
                rel_dis_D_O_Y = (current_defense_xy[d, 1] - current_offense_xy[o, 1]) / COURT_SIZE_Y

                ideal_defender_location = predict_defender_location(current_offense_xy[o], current_ball_xy, hoop_xy)
                rel_dis_D_I_X = defended_hoop_coeff * (current_defense_xy[d, 0] - ideal_defender_location[0]) / COURT_SIZE_X
                rel_dis_D_I_Y = (current_defense_xy[d, 1] - ideal_defender_location[1]) / COURT_SIZE_Y

                if current_ball_xy is not None:
                    rel_dis_D_B_X = defended_hoop_coeff * (current_defense_xy[d, 0] - current_ball_xy[0]) / COURT_SIZE_X
                    rel_dis_D_B_Y = (current_defense_xy[d, 1] - current_ball_xy[1]) / COURT_SIZE_Y
                else:
                    rel_dis_D_B_X = 1.0
                    rel_dis_D_B_Y = 1.0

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

        x_distance = features[t, :, :, 0] * COURT_SIZE_X
        y_distance = features[t, :, :, 1] * COURT_SIZE_Y
        distances = np.hypot(x_distance, y_distance)

        ideal_x = features[t, :, :, 2] * COURT_SIZE_X
        ideal_y = features[t, :, :, 3] * COURT_SIZE_Y
        ideal_distances = np.hypot(ideal_x, ideal_y)

        features[t, :, :, 8] = distances
        features[t, :, :, 9] = ideal_distances

        for o in range(n_offense):
            defender_distances = distances[:, o]

            for d in range(n_defenders):
                distance = defender_distances[d]

                if np.isfinite(distance):
                    features[t, d, o, 10] = 1 + np.sum(defender_distances < distance)
                    features[t, d, o, 11] = 1 + np.sum(distances[d, :] < distance)

            if np.isfinite(defender_distances).all():
                within_five_feet = np.sum(defender_distances <= 5)
                within_one_foot = np.sum(defender_distances <= 1)

                features[t, :, o, 12] = 1 if within_five_feet >= 2 else 0
                features[t, :, o, 13] = 1 if within_one_foot >= 2 else 0

    return features


def create_temporal_features(tracking):
    defense_xy = np.asarray(tracking["defense_xy"], dtype=float)
    offense_xy = np.asarray(tracking["offense_xy"], dtype=float)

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
                cross_correlation_features[t, d, o, 0] = normalized_fixed_lag_correlation(velocity_offense[:, o, :], velocity_defense[:, d, :], t)
                cross_correlation_features[t, d, o, 1] = normalized_fixed_lag_correlation(acceleration_offense[:, o, :], acceleration_defense[:, d, :], t)

    time = np.asarray(tracking["time"], dtype=float)
    time_min = np.min(time)
    time_max = np.max(time)

    if time_max > time_min:
        normalized_time = (time - time_min) / (time_max - time_min)
    else:
        normalized_time = np.zeros_like(time)

    time_feature = np.broadcast_to(normalized_time[:, None, None, None], (len(time), 5, 5, 1))

    return np.concatenate((cross_correlation_features, time_feature), axis=3)


# =============================================================
# TRAINED MODEL PREDICTION
# =============================================================

def predict_ml_model(tracking, model, threshold=0.5, force_assignment=True):
    features = create_features(tracking)
    trained_feature_count = getattr(model, "n_features_in_", features.shape[-1])

    if trained_feature_count in (11, 13, 15, 16):
        features = features[..., :trained_feature_count]

    T = features.shape[0]
    offensive_ids = tracking["offensive_ids"]

    predictions = np.full((T, 5), -1, dtype=int)
    cost_matrices = np.full((T, 5, 5), np.nan, dtype=float)

    for t in range(T):
        frame_features = features[t]
        probabilities = model.predict_proba(frame_features.reshape(-1, frame_features.shape[-1]))[:, 1].reshape(5, 5)
        raw_cost_matrix = 1.0 - probabilities

        cost_matrices[t] = normalize_cost_matrix(raw_cost_matrix)

        if not np.isfinite(raw_cost_matrix).all():
            continue

        defender_indices, offense_indices = linear_sum_assignment(raw_cost_matrix)
        for defender_index, offense_index in zip(defender_indices, offense_indices):
            if force_assignment or probabilities[defender_index, offense_index] >= threshold:
                predictions[t, defender_index] = np.asarray(offensive_ids)[offense_index]

    return predictions, cost_matrices


# =============================================================
# COMBINED PREDICTIONS
# =============================================================

def combine_predictions(cost_matrices, offensive_ids):
    cost_matrices = [np.asarray(matrix, dtype=float) for matrix in cost_matrices]

    if not cost_matrices:
        raise ValueError("At least one cost matrix is required.")

    expected_shape = cost_matrices[0].shape

    if len(expected_shape) != 3 or expected_shape[1:] != (5, 5):
        raise ValueError("Cost matrices must have shape (T, 5, 5).")

    if any(matrix.shape != expected_shape for matrix in cost_matrices):
        raise ValueError("All cost-matrix arrays must have the same shape.")

    T = expected_shape[0]
    offensive_ids = np.asarray(offensive_ids)

    if len(offensive_ids) != 5:
        raise ValueError("Exactly five offensive player IDs are required.")

    combined_predictions = np.full((T, 5), -1, dtype=int)

    for t in range(T):
        valid_matrices = [matrix[t] for matrix in cost_matrices if np.isfinite(matrix[t]).all()]

        if not valid_matrices:
            continue

        combined_cost_matrix = np.mean(valid_matrices, axis=0)
        defender_indices, offense_indices = linear_sum_assignment(combined_cost_matrix)
        combined_predictions[t, defender_indices] = offensive_ids[offense_indices]

    return combined_predictions


def combine_predictions_temporal(cost_matrices, tracking, config):
    cost_matrices = [
        np.asarray(matrix, dtype=float)
        for matrix in cost_matrices
    ]

    if not cost_matrices:
        raise ValueError("At least one cost matrix is required.")

    expected_shape = cost_matrices[0].shape

    if len(expected_shape) != 3 or expected_shape[1:] != (5, 5):
        raise ValueError("Cost matrices must have shape (T, 5, 5).")

    if any(matrix.shape != expected_shape for matrix in cost_matrices):
        raise ValueError("All cost-matrix arrays must have the same shape.")

    T = expected_shape[0]

    offensive_ids = np.asarray(tracking["offensive_ids"])
    times = np.asarray(tracking["time"], dtype=float)
    blocks = np.asarray(tracking["block_id"])

    if len(offensive_ids) != 5:
        raise ValueError("Exactly five offensive IDs are required.")

    if len(times) != T or len(blocks) != T:
        raise ValueError("Tracking arrays have inconsistent lengths.")

    switch_penalty = float(config["switch_penalty_feet_seconds"])
    minimum_duration = float(config["minimum_assignment_seconds"])

    states = np.asarray(
        list(permutations(range(5))),
        dtype=int
    )

    n_states = len(states)

    changes = (states[:, None, :] != states[None, :, :]).sum(axis=2)

    switching_cost = switch_penalty * changes

    predictions = np.full((T, 5), -1, dtype=int)

    # Combine the prediction sources.
    combined_costs = np.full((T, 5, 5), np.nan)

    for t in range(T):
        valid = [
            matrix[t]
            for matrix in cost_matrices
            if np.isfinite(matrix[t]).all()
        ]

        if valid:
            combined_costs[t] = np.mean(valid, axis=0)

    # Process each independent block.
    for block in np.unique(blocks):

        block_ids = np.flatnonzero(blocks == block)

        if len(block_ids) == 0:
            continue

        block_times = times[block_ids]

        valid = np.isfinite(combined_costs[block_ids]).all(axis=(1, 2))

        valid_positions = np.flatnonzero(valid)

        if len(valid_positions) == 0:
            continue

        # Do not bridge invalid frames.
        segments = np.split(valid_positions,np.flatnonzero(np.diff(valid_positions) > 1) + 1)

        for segment in segments:

            if len(segment) == 0:
                continue

            ids = block_ids[segment]
            t = times[ids]

            segment_costs = combined_costs[ids]

            # Calculate frame durations.
            if len(t) > 1:
                differences = np.diff(t)
                positive_differences = differences[differences > 0]

                default_dt = (
                    np.median(positive_differences)
                    if len(positive_differences)
                    else 0.04
                )
            else:
                default_dt = 0.04

            dt = np.r_[default_dt, np.diff(t)]

            if np.any(dt <= 0):
                raise ValueError(
                    "Tracking times must be strictly increasing "
                    "within each block."
                )

            # Calculate assignment costs for all 120 states.
            emissions = np.empty((len(ids), n_states), dtype=float)

            for i in range(len(ids)):
                emissions[i] = segment_costs[i][np.arange(5)[None, :], states].sum(axis=1)

            # Forward dynamic programming.
            costs = emissions[0] * dt[0]

            history = []

            for i in range(1, len(ids)):

                candidates = costs[:, None] + switching_cost

                previous = np.argmin(candidates, axis=0)

                costs = (candidates[previous, np.arange(n_states)] + emissions[i] * dt[i])

                history.append(previous)

            # Backtracking.
            selected_states = np.empty(len(ids), dtype=int)

            selected_states[-1] = np.argmin(costs)

            for i in range(len(history) - 1, -1, -1):
                selected_states[i] = history[i][selected_states[i + 1]]

            # Remove brief whole-assignment runs.
            for _ in range(len(selected_states)):

                edges = np.r_[0, np.flatnonzero(np.diff(selected_states) != 0) + 1, len(selected_states)]

                changed = False

                for j in range(len(edges) - 2):

                    a, b = edges[j:j + 2]

                    duration = t[b] - t[a]

                    if duration < minimum_duration:

                        if a > 0:
                            replacement = selected_states[a - 1]
                        else:
                            replacement = selected_states[b]

                        selected_states[a:b] = replacement

                        changed = True
                        break

                if not changed:
                    break

            # Convert states into offensive player IDs.
            predictions[ids] = offensive_ids[states[selected_states]]

    return predictions


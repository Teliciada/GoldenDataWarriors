import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
from matplotlib.widgets import Button, Slider, RadioButtons, TextBox
from matplotlib import pyplot as plt
from tkinter import messagebox
import tkinter as tk
import os
from pathlib import Path

# ============================================================
# 1. Load and prepare tracking data
# ============================================================

npz_mode_active = False # when false, then CSV mode is active
public_data_filepath = "public_data/0021500001_P1_E0002.npz"

# Used only in CSV mode.
traj_filepath = "data/0021500436-tracking.csv"
event = 549  # Deng 25' 3PT Jump Shot (9 PTS)
possession_number = 1  # Starting possession number; additional possessions in the event are numbered consecutively.
#event = 452  # Holiday 2' Jump Bank Shot (9 PTS)
#event = 549  # Wade 16' Fadeaway Jumper (15 PTS)
#event = 556  # MISS Wade 6' Jump Bank Shot
#event = 108  # Davis Cutting Dunk Shot (4 PTS)
#event = 109  # MISS Whiteside 4' Hook Shot
#event = 200

team_map = {"1610612748": ("Miami", "(H)"), "1610612740": ("New Orleans", "(A)")}

if npz_mode_active:
    public_path = Path(public_data_filepath)
    possession_id = public_path.stem
    output_dir = public_path.parent
    label_file = output_dir / f"{possession_id}_labeled.csv"
    annotation_file = output_dir / f"my_annotations_{possession_id}.csv"
    frame_col = "time"

    with np.load(public_data_filepath, allow_pickle=False) as public_data:
        required_arrays = {
            "defense_xy", "offense_xy", "ball_xyz", "defender_ids",
            "offensive_ids", "time", "game_clock", "shot_clock", "block_id"
        }
        missing_arrays = required_arrays - set(public_data.files)
        if missing_arrays:
            raise ValueError(f"Public data file is missing arrays: {sorted(missing_arrays)}")

        defense_xy = np.asarray(public_data["defense_xy"])
        offense_xy = np.asarray(public_data["offense_xy"])
        ball_xyz = np.asarray(public_data["ball_xyz"])
        defender_ids = np.asarray(public_data["defender_ids"]).astype(int)
        offensive_ids = np.asarray(public_data["offensive_ids"]).astype(int)
        time_values = np.asarray(public_data["time"])
        game_clock_values = np.asarray(public_data["game_clock"])
        shot_clock_values = np.asarray(public_data["shot_clock"])
        block_ids = np.asarray(public_data["block_id"])

    T = len(time_values)
    if defense_xy.shape != (T, 5, 2):
        raise ValueError(f"defense_xy must have shape (T, 5, 2); got {defense_xy.shape}")
    if offense_xy.shape != (T, 5, 2):
        raise ValueError(f"offense_xy must have shape (T, 5, 2); got {offense_xy.shape}")
    if ball_xyz.shape != (T, 3):
        raise ValueError(f"ball_xyz must have shape (T, 3); got {ball_xyz.shape}")
    if defender_ids.shape != (5,) or offensive_ids.shape != (5,):
        raise ValueError("defender_ids and offensive_ids must each have shape (5,)")
    for name, values in [("game_clock", game_clock_values), ("shot_clock", shot_clock_values), ("block_id", block_ids)]:
        if values.shape != (T,):
            raise ValueError(f"{name} must have shape (T,); got {values.shape}")
    if time_values.shape != (T,):
        raise ValueError(f"time must have shape (T,); got {time_values.shape}")
    if len(set(defender_ids.tolist())) != 5 or len(set(offensive_ids.tolist())) != 5:
        raise ValueError("Player IDs must be unique within defender_ids and offensive_ids.")
    if set(defender_ids.tolist()) & set(offensive_ids.tolist()):
        raise ValueError("A player ID cannot be both a defender and an offensive player.")

    rows = []
    for frame_idx in range(T):
        for col, pid in enumerate(defender_ids):
            rows.append({
                "time": time_values[frame_idx], "game_clock": game_clock_values[frame_idx],
                "shot_clock": shot_clock_values[frame_idx], "block_id": block_ids[frame_idx],
                "player_id": int(pid), "team_id": np.nan,
                "x_loc": defense_xy[frame_idx, col, 0], "y_loc": defense_xy[frame_idx, col, 1],
                "is_defender": True
            })
        for col, pid in enumerate(offensive_ids):
            rows.append({
                "time": time_values[frame_idx], "game_clock": game_clock_values[frame_idx],
                "shot_clock": shot_clock_values[frame_idx], "block_id": block_ids[frame_idx],
                "player_id": int(pid), "team_id": np.nan,
                "x_loc": offense_xy[frame_idx, col, 0], "y_loc": offense_xy[frame_idx, col, 1],
                "is_defender": False
            })
        rows.append({
            "time": time_values[frame_idx], "game_clock": game_clock_values[frame_idx],
            "shot_clock": shot_clock_values[frame_idx], "block_id": block_ids[frame_idx],
            "player_id": -1, "team_id": np.nan,
            "x_loc": ball_xyz[frame_idx, 0], "y_loc": ball_xyz[frame_idx, 1],
            "is_defender": False
        })

    traj = pd.DataFrame(rows)
    traj["guards_player_id"] = -1
    print(f"Loaded public tracking data: {public_data_filepath}")
    print("Data frames:", T)

    df_stretch = traj.copy()
    team_ids = []
    team_colors = {}
else:
    tracking_path = Path(traj_filepath)
    tracking_filename = tracking_path.name
    tracking_suffix = "-tracking.csv"
    if not tracking_filename.endswith(tracking_suffix):
        raise ValueError(
            f"Expected traj_filepath to end with '{tracking_suffix}', got: {tracking_filename}"
        )
    game_id = tracking_filename[:-len(tracking_suffix)]
    if not game_id:
        raise ValueError(f"Could not extract game_id from traj_filepath: {traj_filepath}")

    try:
        possession_number_int = int(possession_number)
        event_int = int(event)
    except (TypeError, ValueError):
        raise ValueError("possession_number and event must be integers.")
    if possession_number_int < 1:
        raise ValueError("possession_number must be a positive integer.")
    if event_int < 0:
        raise ValueError("event must be non-negative.")

    possession_id = f"{game_id}_P{possession_number_int}_E{event_int:04d}"
    output_dir = tracking_path.parent
    label_file = output_dir / f"event_{event_int}_labeled.csv"
    annotation_file = output_dir / f"my_annotations_{possession_id}.csv"
    frame_col = "game_clock"
    traj = pd.read_csv(traj_filepath)
    print("Data rows:", len(traj))

    def extract_stretch_of_game(df, selected_event):
        df_event = df[df["event_id"] == selected_event].copy()
        df_event["team_name"] = df_event["team_id"].astype(str).map(lambda x: team_map.get(x, ("Unknown", ""))[0])
        df_event["team_order"] = df_event["team_name"].map({"Miami": 0, "New Orleans": 1, "Unknown": 2})
        return df_event.sort_values(["team_order", "player_id", "game_clock"], ascending=[True, True, False])

    def clean_up_stretch_of_game(df, bad_times, player_id):
        df_cleaned = df.copy()
        player_data = df_cleaned[df_cleaned["player_id"] == player_id].copy()
        valid_data = player_data[~player_data["game_clock"].isin(bad_times)].sort_values("game_clock", ascending=False)
        for bad_time in bad_times:
            bad_indices = player_data.index[player_data["game_clock"] == bad_time]
            if len(bad_indices) == 0:
                print(f"Warning: no row found at game clock {bad_time}")
                continue
            idx = bad_indices[0]
            before = valid_data[valid_data["game_clock"] > bad_time]
            after = valid_data[valid_data["game_clock"] < bad_time]
            if before.empty or after.empty:
                print(f"Warning: cannot interpolate at {bad_time}; neighboring valid observation missing.")
                continue
            before, after = before.iloc[0], after.iloc[0]
            denominator = before["game_clock"] - after["game_clock"]
            if denominator == 0:
                continue
            weight = (before["game_clock"] - bad_time) / denominator
            for col in ["x_loc", "y_loc"]:
                df_cleaned.loc[idx, col] = before[col] + weight * (after[col] - before[col])
        return df_cleaned

    df_stretch = extract_stretch_of_game(traj, event)
    if df_stretch.empty:
        raise ValueError(f"No tracking data found for event {event}.")
    if event == 543:
        df_stretch = clean_up_stretch_of_game(df_stretch, [155.83, 155.79], -1)
    team_ids = sorted(df_stretch.loc[df_stretch["player_id"] != -1, "team_id"].dropna().unique(), key=str)
    team_colors = {team_ids[0]: "tab:blue", team_ids[1]: "tab:orange"} if len(team_ids) == 2 else {}

print("Data rows of possession:", len(df_stretch))
print("Game clock max:", df_stretch["game_clock"].max())
print("Game clock min:", df_stretch["game_clock"].min())

# ============================================================
# 2. Validate tracking data
# ============================================================

required_cols = {frame_col, "game_clock", "player_id", "x_loc", "y_loc"}
if not npz_mode_active:
    required_cols.add("team_id")
missing_cols = required_cols - set(df_stretch.columns)
if missing_cols:
    raise ValueError(f"Missing required columns: {sorted(missing_cols)}")
if df_stretch[frame_col].isna().any():
    raise ValueError(f"Some rows have missing {frame_col} values.")
if df_stretch[["x_loc", "y_loc"]].isna().any().any():
    raise ValueError("Some tracking positions are missing.")

ball_mask = df_stretch["player_id"] == -1
frame_checks = df_stretch.groupby(frame_col).agg(
    rows=("player_id", "size"),
    balls=("player_id", lambda s: (s == -1).sum()),
    players=("player_id", lambda s: s[s != -1].nunique()),
    unique_ids=("player_id", "nunique")
)
invalid = frame_checks[(frame_checks["players"] != 10) | (frame_checks["unique_ids"] - frame_checks["balls"] != 10) | (frame_checks["balls"] != 1)]
if not invalid.empty:
    raise ValueError(f"Some frames do not contain exactly 10 distinct players and one ball.\nInvalid frames:\n{invalid}")

if not npz_mode_active:
    team_ids = sorted(df_stretch.loc[~ball_mask, "team_id"].dropna().unique(), key=str)
    if len(team_ids) != 2:
        raise ValueError(f"Expected exactly 2 teams, found {team_ids}")
    team_counts = df_stretch.loc[~ball_mask].groupby("player_id")["team_id"].nunique(dropna=False)
    if (team_counts > 1).any():
        raise ValueError(f"Players with inconsistent team IDs: {team_counts[team_counts > 1].index.tolist()}")

# ============================================================
# 3. Calculate smoothed motion metrics
# ============================================================

window_length = 25
polyorder = 2
dt = 0.04
mode = "interp"

df_stretch_smoothed_motion = df_stretch.copy().sort_values(["player_id", frame_col], ascending=[True, npz_mode_active])

for player_id, indices in df_stretch_smoothed_motion.groupby("player_id").groups.items():
    player_data = df_stretch_smoothed_motion.loc[indices]
    n = len(player_data)
    win = min(window_length, n if n % 2 == 1 else n - 1)

    if win <= polyorder:
        df_stretch_smoothed_motion.loc[indices, ["vx_smooth", "vy_smooth", "ax_smooth", "ay_smooth"]] = np.nan
        continue

    x = player_data["x_loc"].to_numpy()
    y = player_data["y_loc"].to_numpy()

    df_stretch_smoothed_motion.loc[indices, "vx_smooth"] = savgol_filter(x, win, polyorder, deriv=1, delta=dt, mode=mode)
    df_stretch_smoothed_motion.loc[indices, "vy_smooth"] = savgol_filter(y, win, polyorder, deriv=1, delta=dt, mode=mode)
    df_stretch_smoothed_motion.loc[indices, "ax_smooth"] = savgol_filter(x, win, polyorder, deriv=2, delta=dt, mode=mode)
    df_stretch_smoothed_motion.loc[indices, "ay_smooth"] = savgol_filter(y, win, polyorder, deriv=2, delta=dt, mode=mode)

df_stretch_smoothed_motion["velocity_smooth"] = np.sqrt(df_stretch_smoothed_motion["vx_smooth"] ** 2 + df_stretch_smoothed_motion["vy_smooth"] ** 2)
df_stretch_smoothed_motion["acceleration_smooth"] = np.sqrt(df_stretch_smoothed_motion["ax_smooth"] ** 2 + df_stretch_smoothed_motion["ay_smooth"] ** 2)

metrics = ["velocity_smooth", "acceleration_smooth"]
player_metrics = df_stretch_smoothed_motion.groupby("player_id")[metrics].agg(["mean", "std", "min", "max", "median"])
print("\nPlayer motion metrics:")
print(player_metrics.round(3))



# ============================================================
# 4. Initialize frame-specific labels (load saved labels only in CSV mode)
# ============================================================

label_cols = ["is_defender", "guards_player_id"]
key_cols = [frame_col, "player_id"]
df_stretch_labeled = df_stretch_smoothed_motion.copy()


if npz_mode_active:
    # Public-data mode always starts from the NPZ source alone.
    # Neither the frame-level *_labeled.csv nor my_annotations_*.csv is read.
    # Player roles are fixed by the defender_ids/offensive_ids arrays, and all
    # guard assignments start unassigned for a fresh annotation session.
    defender_id_set = {int(pid) for pid in defender_ids}
    offensive_id_set = {int(pid) for pid in offensive_ids}
    df_stretch_labeled["is_defender"] = df_stretch_labeled["player_id"].isin(defender_id_set)
    df_stretch_labeled["guards_player_id"] = -1
    print("Public-data mode: initialized fresh labels from NPZ data; no CSV files were loaded.")

else:
    # Only CSV/event mode reads its previously saved frame-level labels.
    df_stretch_labeled = df_stretch_labeled.drop(columns=label_cols, errors="ignore")
    df_stretch_labeled["is_defender"] = False
    df_stretch_labeled["guards_player_id"] = -1

    if os.path.exists(label_file):
        saved_labels = pd.read_csv(label_file)
        missing = set(key_cols + label_cols) - set(saved_labels.columns)
        if missing:
            raise ValueError(f"Saved label file is missing columns: {sorted(missing)}")

        saved_labels = saved_labels[key_cols + label_cols].drop_duplicates(
            subset=key_cols, keep="last"
        ).copy()
        saved_labels["is_defender"] = saved_labels["is_defender"].astype(str).str.lower().isin(
            ["true", "1", "yes"]
        )
        saved_labels["guards_player_id"] = pd.to_numeric(
            saved_labels["guards_player_id"], errors="coerce"
        )
        saved_labels = saved_labels.rename(columns={
            "is_defender": "is_defender_saved",
            "guards_player_id": "guards_player_id_saved",
        })
        df_stretch_labeled = df_stretch_labeled.merge(
            saved_labels, on=key_cols, how="left", validate="one_to_one"
        )
        df_stretch_labeled["is_defender"] = df_stretch_labeled["is_defender_saved"].combine_first(
            df_stretch_labeled["is_defender"]
        )
        df_stretch_labeled["guards_player_id"] = df_stretch_labeled[
            "guards_player_id_saved"
        ].combine_first(df_stretch_labeled["guards_player_id"])
        df_stretch_labeled = df_stretch_labeled.drop(
            columns=["is_defender_saved", "guards_player_id_saved"]
        )
        print(f"Loaded existing labels from {label_file}")
    else:
        print(f"No saved label file found. Starting fresh: {label_file}")

# Reassert public roles as an invariant; guard assignments remain fresh in NPZ mode.
if npz_mode_active:
    df_stretch_labeled["is_defender"] = df_stretch_labeled["player_id"].isin(defender_id_set)

df_stretch_labeled["is_defender"] = df_stretch_labeled["is_defender"].fillna(False).astype(bool)
df_stretch_labeled["guards_player_id"] = pd.to_numeric(
    df_stretch_labeled["guards_player_id"], errors="coerce"
).fillna(-1).astype(int)
ball_mask = df_stretch_labeled["player_id"] == -1
df_stretch_labeled.loc[ball_mask, "is_defender"] = False
df_stretch_labeled.loc[ball_mask, "guards_player_id"] = -1

# The public clip is chronological by `time`; the original CSV workflow remains game-clock descending.
frame_times = sorted(df_stretch_labeled[frame_col].unique(), reverse=not npz_mode_active)
if len(frame_times) == 0:
    raise ValueError("No valid frames found.")

# ============================================================
# 5. Build interactive figure
# ============================================================

fig, ax = plt.subplots(figsize=(18, 10))
plt.subplots_adjust(left=0.06, right=0.70, bottom=0.34, top=0.92)

slider_ax = fig.add_axes([0.12, 0.22, 0.52, 0.035])
frame_slider = Slider(slider_ax, "Frame", 0, len(frame_times) - 1, valinit=0, valstep=1)

# First row of buttons
prev_ax = fig.add_axes([0.08, 0.13, 0.10, 0.05])
next_ax = fig.add_axes([0.21, 0.13, 0.10, 0.05])
next_no_copy_ax = fig.add_axes([0.34, 0.13, 0.18, 0.05])
clear_frame_ax = fig.add_axes([0.57, 0.13, 0.18, 0.05])
clear_future_labels_ax = fig.add_axes([0.57, 0.06, 0.18, 0.05])

# Second row: aligned underneath Previous and Next
next_10_ax = fig.add_axes([0.08, 0.06, 0.10, 0.05])
next_50_ax = fig.add_axes([0.21, 0.06, 0.10, 0.05])

prev_button = Button(prev_ax, "Previous")
next_button = Button(next_ax, "Next")
next_no_copy_button = Button(next_no_copy_ax, "Next (No Copy)")
clear_frame_button = Button(clear_frame_ax, "Clear Frame Labels")
clear_future_labels_button = Button(clear_future_labels_ax, "Clear All Future Frame Labels")

next_10_button = Button(next_10_ax, "Next 10 Frames")
next_50_button = Button(next_50_ax, "Next 50 Frames")

defender_ax = fig.add_axes([0.80, 0.75, 0.17, 0.055])
guard_ax = fig.add_axes([0.80, 0.64, 0.17, 0.055])

defender_box = TextBox(defender_ax, "Defender ID", initial="", label_pad=0.08)
guard_box = TextBox(guard_ax, "Guard ID", initial="-1", label_pad=0.08)

if not npz_mode_active:
    team_ax = fig.add_axes([0.82, 0.44, 0.14, 0.12])
    team_labels = [f"{team_map.get(str(t), ('Unknown', ''))[0]} {team_map.get(str(t), ('Unknown', ''))[1]}" for t in team_ids]
    team_radio = RadioButtons(team_ax, team_labels, active=0)
    fig.text(0.80, 0.57, "Select team")

    team_def_ax = fig.add_axes([0.80, 0.35, 0.17, 0.055])
    team_off_ax = fig.add_axes([0.80, 0.28, 0.17, 0.055])
    team_def_button = Button(team_def_ax, "Team: Defenders")
    team_off_button = Button(team_off_ax, "Team: Offense")

mark_def_ax = fig.add_axes([0.80, 0.18, 0.17, 0.055])
assign_ax = fig.add_axes([0.80, 0.11, 0.17, 0.055])
clear_ax = fig.add_axes([0.80, 0.04, 0.17, 0.055])

mark_def_button = Button(mark_def_ax, "Set defender = True")
assign_button = Button(assign_ax, "Assign guard")
clear_button = Button(clear_ax, "Clear guard")
if npz_mode_active:
    mark_def_ax.set_visible(False)

save_ax = fig.add_axes([0.34, 0.06, 0.18, 0.05])
save_button = Button(save_ax, "Save Labeled CSV")

status_text = fig.text(0.5, 0.01, "", ha="center", va="bottom")


# ============================================================
# 6. Helper functions
# ============================================================

def current_frame_time():
    return frame_times[int(frame_slider.val)]


def get_player_id(text):
    try:
        return int(text.strip())
    except (ValueError, AttributeError):
        raise ValueError("Enter a valid integer player ID.")


def player_rows(player_id):
    return df_stretch_labeled["player_id"] == player_id


def current_frame_player_rows(player_id):
    return (df_stretch_labeled[frame_col] == current_frame_time()) & (df_stretch_labeled["player_id"] == player_id)


# ============================================================
# 7. Render selected frame
# ============================================================

def render_frame(_=None):
    frame_time = current_frame_time()
    frame = df_stretch_labeled[df_stretch_labeled[frame_col] == frame_time]

    ax.clear()

    for _, row in frame.iterrows():
        pid = row["player_id"]
        is_ball = pid == -1

        if is_ball:
            color, marker, size = "black", "*", 180
        else:
            if npz_mode_active:
                color = "tab:blue" if bool(row["is_defender"]) else "tab:orange"
            else:
                color = team_colors.get(row["team_id"], "gray")
            marker, size = "o", 85

        ax.scatter(row["x_loc"], row["y_loc"], color=color, marker=marker, s=size, edgecolors="white" if not is_ball else "black", linewidths=0.7, zorder=3)

        if is_ball:
            annotation = "Ball"
        else:
            annotation = str(pid)
            if bool(row["is_defender"]):
                guard_id = int(row["guards_player_id"])
                annotation += f"\nD → {guard_id}" if guard_id != -1 else "\nD → —"

        ax.annotate(annotation, (row["x_loc"], row["y_loc"]), xytext=(5, 5), textcoords="offset points", fontsize=8, color=color, fontweight="bold")

    ax.plot([0, 94, 94, 0, 0], [0, 0, 50, 50, 0], color="black", linewidth=1)
    ax.axvline(47, color="gray", linestyle="--", linewidth=1)

    if npz_mode_active:
        ax.scatter([], [], color="tab:blue", label="Defender")
        ax.scatter([], [], color="tab:orange", label="Offensive player")
    else:
        for tid in team_ids:
            team_name, home_away = team_map.get(str(tid), ("Unknown", ""))
            ax.scatter([], [], color=team_colors[tid], label=f"{team_name} {home_away}")

    ax.scatter([], [], color="black", marker="*", s=100, label="Ball")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=True, fontsize=9)

    ax.set_xlim(-2, 96)
    ax.set_ylim(52, -2)
    ax.set_aspect("equal")
    ax.set_xlabel("X Location")
    ax.set_ylabel("Y Location")
    if npz_mode_active:
        header_label = possession_id
    else:
        header_label = f"Game ID: {game_id} | Event ID: {event_int}"
    ax.set_title(
        f"Frame {int(frame_slider.val) + 1}/{len(frame_times)} | "
        f"Game clock: {frame['game_clock'].iloc[0]:.2f} | {header_label}"
    )

    status_text.set_text(f"Rows: {len(frame)} | Players: {(frame['player_id'] != -1).sum()} | Ball: {(frame['player_id'] == -1).sum()}")
    if fig.canvas.manager is not None:
        fig.canvas.draw_idle()



# ============================================================
# 8. Navigation with label carry-forward on Next only
# ============================================================

def go_previous(_):
    current_idx = int(frame_slider.val)
    if current_idx > 0:
        frame_slider.set_val(current_idx - 1)


def go_next(_):
    current_idx = int(frame_slider.val)

    if current_idx < len(frame_times) - 1:
        current_time = frame_times[current_idx]
        next_time = frame_times[current_idx + 1]

        current_frame = df_stretch_labeled[df_stretch_labeled[frame_col] == current_time]
        next_frame = df_stretch_labeled[df_stretch_labeled[frame_col] == next_time]

        if npz_mode_active:
            # Fill only missing defender assignments. A partially labeled frame
            # must not block carry-forward for its other defenders, and existing
            # non-empty assignments must never be overwritten.
            current_frame_players = current_frame.set_index("player_id")
            for idx, row in next_frame[next_frame["is_defender"]].iterrows():
                player_id = int(row["player_id"])
                current_guard = int(row["guards_player_id"]) if pd.notna(row["guards_player_id"]) else -1
                previous_guard = (
                    int(current_frame_players.loc[player_id, "guards_player_id"])
                    if player_id in current_frame_players.index
                    and pd.notna(current_frame_players.loc[player_id, "guards_player_id"])
                    else -1
                )
                if current_guard == -1 and previous_guard != -1:
                    df_stretch_labeled.loc[idx, "guards_player_id"] = previous_guard
        else:
            next_frame_labeled = next_frame["is_defender"].fillna(False).astype(bool) | (next_frame["guards_player_id"].fillna(-1) != -1)
            if not next_frame_labeled.any():
                current_frame_players = current_frame.set_index("player_id")
                for idx, row in next_frame.iterrows():
                    player_id = row["player_id"]
                    if player_id in current_frame_players.index:
                        df_stretch_labeled.loc[idx, ["is_defender", "guards_player_id"]] = current_frame_players.loc[player_id, ["is_defender", "guards_player_id"]].values

        # Advance to the next frame
        frame_slider.set_val(current_idx + 1)

def copy_labels_if_frame_unlabeled(current_time, next_time):
    current_frame = df_stretch_labeled[df_stretch_labeled[frame_col] == current_time]
    next_frame = df_stretch_labeled[df_stretch_labeled[frame_col] == next_time]

    current_frame_players = current_frame.set_index("player_id")
    if npz_mode_active:
        for idx, row in next_frame[next_frame["is_defender"]].iterrows():
            player_id = int(row["player_id"])
            next_guard = int(row["guards_player_id"]) if pd.notna(row["guards_player_id"]) else -1
            previous_guard = (
                int(current_frame_players.loc[player_id, "guards_player_id"])
                if player_id in current_frame_players.index
                and pd.notna(current_frame_players.loc[player_id, "guards_player_id"])
                else -1
            )
            if next_guard == -1 and previous_guard != -1:
                df_stretch_labeled.loc[idx, "guards_player_id"] = previous_guard
    else:
        next_frame_labeled = next_frame["is_defender"].fillna(False).astype(bool) | (next_frame["guards_player_id"].fillna(-1) != -1)
        if not next_frame_labeled.any():
            for idx, row in next_frame.iterrows():
                player_id = row["player_id"]
                if player_id in current_frame_players.index:
                    df_stretch_labeled.loc[idx, ["is_defender", "guards_player_id"]] = current_frame_players.loc[player_id, ["is_defender", "guards_player_id"]].values


def go_next_n(n):
    current_idx = int(frame_slider.val)
    final_idx = min(current_idx + n, len(frame_times) - 1)

    for idx in range(current_idx, final_idx):
        current_time = frame_times[idx]
        next_time = frame_times[idx + 1]
        copy_labels_if_frame_unlabeled(current_time, next_time)

    frame_slider.set_val(final_idx)


def go_next_10(_):
    go_next_n(10)


def go_next_50(_):
    go_next_n(50)


def go_next_no_copy(_):
    current_idx = int(frame_slider.val)

    if current_idx >= len(frame_times) - 1:
        return

    # Advance to the next frame without modifying any labels.
    frame_slider.set_val(current_idx + 1)

    next_time = frame_times[current_idx + 1]
    status_text.set_text(f"Moved to frame {next_time:.2f} without copying labels.")
    fig.canvas.draw_idle()


# ============================================================
# 9. Frame-specific individual labeling
# ============================================================

def set_player_defender(_):
    try:
        if npz_mode_active:
            raise ValueError("In public-data mode, defender roles are fixed by defender_ids in the NPZ file.")
        pid = get_player_id(defender_box.text)

        if pid == -1 or not player_rows(pid).any():
            raise ValueError(f"Player ID {pid} does not exist or is the ball.")

        df_stretch_labeled.loc[current_frame_player_rows(pid), "is_defender"] = True
        render_frame()

    except ValueError as e:
        status_text.set_text(str(e))
        fig.canvas.draw_idle()


def assign_guard(_):
    try:
        defender_id = get_player_id(defender_box.text)
        guard_id = get_player_id(guard_box.text)

        if defender_id == -1 or not player_rows(defender_id).any():
            raise ValueError("Enter a valid player ID for the defender.")

        if npz_mode_active and defender_id not in defender_id_set:
            raise ValueError(f"Player {defender_id} is not listed in defender_ids in the NPZ file.")
        if guard_id != -1 and (guard_id == defender_id or not player_rows(guard_id).any()):
            raise ValueError("Guard ID must be another existing player or -1.")
        if npz_mode_active and guard_id != -1 and guard_id not in offensive_id_set:
            raise ValueError(f"Player {guard_id} is not listed in offensive_ids in the NPZ file.")

        mask = current_frame_player_rows(defender_id)
        if not npz_mode_active:
            df_stretch_labeled.loc[mask, "is_defender"] = True
        df_stretch_labeled.loc[mask, "guards_player_id"] = guard_id
        render_frame()

    except ValueError as e:
        status_text.set_text(str(e))
        fig.canvas.draw_idle()


def clear_guard(_):
    try:
        defender_id = get_player_id(defender_box.text)

        if defender_id == -1 or not player_rows(defender_id).any():
            raise ValueError("Enter a valid player ID for the defender.")
        if npz_mode_active and defender_id not in defender_id_set:
            raise ValueError(f"Player {defender_id} is not listed in defender_ids in the NPZ file.")

        df_stretch_labeled.loc[current_frame_player_rows(defender_id), "guards_player_id"] = -1
        render_frame()

    except ValueError as e:
        status_text.set_text(str(e))
        fig.canvas.draw_idle()

def clear_current_frame_labels(_):
    frame_time = current_frame_time()
    frame_mask = (df_stretch_labeled[frame_col] == frame_time) & (df_stretch_labeled["player_id"] != -1)

    if not npz_mode_active:
        df_stretch_labeled.loc[frame_mask, "is_defender"] = False
    df_stretch_labeled.loc[frame_mask, "guards_player_id"] = -1

    render_frame()
    status_text.set_text(f"Cleared all labels for frame {frame_time:.2f}.")
    fig.canvas.draw_idle()


def clear_all_future_frame_labels(_):
    """Clear labels from the currently selected frame through the end of the event."""
    current_idx = int(frame_slider.val)
    future_times = frame_times[current_idx:]
    future_mask = (
        df_stretch_labeled[frame_col].isin(future_times)
        & (df_stretch_labeled["player_id"] != -1)
    )

    rows_cleared = int(future_mask.sum())
    if not npz_mode_active:
        df_stretch_labeled.loc[future_mask, "is_defender"] = False
    df_stretch_labeled.loc[future_mask, "guards_player_id"] = -1

    render_frame()
    status_text.set_text(
        f"Cleared all labels from frame {current_idx + 1} through the end "
        f"of the event ({len(future_times)} frames, {rows_cleared} player rows)."
    )
    fig.canvas.draw_idle()


# ============================================================
# 10. Frame-specific team labeling
# ============================================================

def set_selected_team_defense(is_defender):
    """Set one team as defense and keep the two teams' roles mutually exclusive."""
    if npz_mode_active:
        return
    selected_team_label = team_radio.value_selected
    selected_team = team_ids[team_labels.index(selected_team_label)]
    frame_time = current_frame_time()

    frame_players = (
        (df_stretch_labeled[frame_col] == frame_time)
        & (df_stretch_labeled["player_id"] != -1)
    )
    team_mask = frame_players & (df_stretch_labeled["team_id"] == selected_team)

    if is_defender:
        # When a team becomes the defense, the opposing team must become offense.
        # This makes possession changes detectable from the frame-level labels.
        newly_defending = team_mask & ~df_stretch_labeled["is_defender"].astype(bool)
        opposing_mask = frame_players & (df_stretch_labeled["team_id"] != selected_team)
        df_stretch_labeled.loc[opposing_mask, "is_defender"] = False
        df_stretch_labeled.loc[opposing_mask, "guards_player_id"] = -1
        df_stretch_labeled.loc[newly_defending, "guards_player_id"] = -1
        df_stretch_labeled.loc[team_mask, "is_defender"] = True
    else:
        df_stretch_labeled.loc[team_mask, "is_defender"] = False
        df_stretch_labeled.loc[team_mask, "guards_player_id"] = -1

    render_frame()

# ============================================================
# 12. Save labeled data and possession-segment annotations
# ============================================================

def identify_csv_possessions(df):
    """Return consecutive possession runs, split whenever the defending team changes.

    A frame identifies a defensive team only when it has exactly five distinct
    defenders and all five belong to the same team. Incompletely labeled or
    ambiguous frames are skipped rather than assigned to the wrong possession.
    """
    ordered_frames = sorted(df[frame_col].dropna().unique(), reverse=True)
    possession_runs = []
    current_team = None
    current_frames = []
    ambiguous_frames = 0

    for frame_value in ordered_frames:
        frame = df[(df[frame_col] == frame_value) & (df["player_id"] != -1)]
        defenders = frame[frame["is_defender"].fillna(False).astype(bool)]

        defensive_team = None
        if len(defenders) == 5 and defenders["player_id"].nunique() == 5:
            defender_teams = defenders["team_id"].dropna().unique()
            if len(defender_teams) == 1:
                defensive_team = defender_teams[0]

        if defensive_team is None:
            ambiguous_frames += 1
            # Ignore unclassified frames. If the next classified frame has the
            # same defense, it remains in the same possession; a different team
            # starts a new possession below.
            continue

        if current_team is None:
            current_team = defensive_team
            current_frames = [frame_value]
        elif defensive_team == current_team:
            current_frames.append(frame_value)
        else:
            possession_runs.append((current_team, current_frames))
            current_team = defensive_team
            current_frames = [frame_value]

    if current_team is not None and current_frames:
        possession_runs.append((current_team, current_frames))

    return possession_runs, ambiguous_frames


def create_possession_annotations(
    df,
    possession_id_for_output=None,
    defensive_team_id=None,
    ordered_frame_values=None,
):
    """Create five-row matchup segments for one possession."""
    current_possession_id = possession_id if possession_id_for_output is None else possession_id_for_output
    output_columns = [
        "possession_id", "possession_segment_id", "segment_start_game_clock_s",
        "segment_end_game_clock_s", "defender_id", "guarded_offensive_player_id", "difficulty"
    ]
    player_data = df[df["player_id"] != -1].copy()
    if ordered_frame_values is None:
        ordered_frames = sorted(
            player_data[frame_col].dropna().unique(),
            reverse=not npz_mode_active,
        )
    else:
        ordered_frames = list(ordered_frame_values)

    frame_signatures = []
    for frame_value in ordered_frames:
        frame = player_data[player_data[frame_col] == frame_value]
        defenders = frame[frame["is_defender"].fillna(False).astype(bool)]
        if defensive_team_id is not None:
            defenders = defenders[defenders["team_id"] == defensive_team_id]
        defenders = defenders.sort_values("player_id")

        if len(defenders) != 5 or defenders["player_id"].nunique() != 5:
            signature = None
        else:
            pairs = tuple(
                (int(row.player_id), int(row.guards_player_id))
                for row in defenders.itertuples()
            )
            signature = pairs

        game_clock_value = float(frame["game_clock"].iloc[0])
        frame_signatures.append((signature, game_clock_value))

    # Run-length encode consecutive frames with exactly the same five assignments.
    runs = []
    current_signature = None
    run_start_clock = None
    run_end_clock = None
    run_active = False

    def finish_run():
        if run_active and current_signature is not None:
            runs.append((current_signature, run_start_clock, run_end_clock))

    for signature, clock_value in frame_signatures:
        if not run_active:
            current_signature = signature
            run_start_clock = run_end_clock = clock_value
            run_active = True
        elif signature == current_signature:
            run_end_clock = clock_value
        else:
            finish_run()
            current_signature = signature
            run_start_clock = run_end_clock = clock_value
            run_active = True
    finish_run()

    records = []
    segment_number = 0
    for signature, start_clock, end_clock in runs:
        # Exclude a segment if any defender has no assigned offensive player.
        if signature is None or any(guard_id == -1 for _, guard_id in signature):
            continue
        segment_number += 1
        segment_id = f"{current_possession_id}_S{segment_number:02d}"
        for defender_id, offensive_id in signature:
            records.append({
                "possession_id": current_possession_id,
                "possession_segment_id": segment_id,
                "segment_start_game_clock_s": start_clock,
                "segment_end_game_clock_s": end_clock,
                "defender_id": defender_id,
                "guarded_offensive_player_id": offensive_id,
                "difficulty": "",
            })

    return pd.DataFrame(records, columns=output_columns)


def create_public_format_npz_for_csv_possession(
    possession_df,
    ordered_frame_values,
    defensive_team_id,
    output_path,
    selected_event_id,
):
    """Export one CSV-derived possession using the public-data NPZ schema.

    The schema is intentionally identical to the public-data input:
    defense_xy, offense_xy, ball_xyz, defender_ids, offensive_ids, time,
    game_clock, shot_clock, and block_id.

    The five defender and five offensive IDs must remain constant throughout
    a possession because the public-data schema stores one ID vector for the
    whole clip.
    """
    if npz_mode_active:
        raise RuntimeError("CSV-to-NPZ export must not run in public-data mode.")
    if not ordered_frame_values:
        raise ValueError("Cannot export an NPZ for a possession with no frames.")

    # Candidate source column for the ball's vertical coordinate. The CSV
    # tracking export commonly contains only x/y; in that case z is NaN.
    z_candidates = ("ball_z", "z_loc", "ball_z_loc", "z", "ball_height", "height")
    z_column = next((name for name in z_candidates if name in possession_df.columns), None)

    first_frame = possession_df[possession_df[frame_col] == ordered_frame_values[0]]
    first_players = first_frame[first_frame["player_id"] != -1]
    first_defenders = first_players[first_players["team_id"] == defensive_team_id]
    first_offense = first_players[first_players["team_id"] != defensive_team_id]

    defender_ids = np.sort(first_defenders["player_id"].dropna().astype(int).unique())
    offensive_ids = np.sort(first_offense["player_id"].dropna().astype(int).unique())
    if defender_ids.shape != (5,):
        raise ValueError(
            f"Possession NPZ export requires exactly five defenders in its first frame; "
            f"found {len(defender_ids)}."
        )
    if offensive_ids.shape != (5,):
        raise ValueError(
            f"Possession NPZ export requires exactly five offensive players in its first frame; "
            f"found {len(offensive_ids)}."
        )

    T = len(ordered_frame_values)
    defense_xy = np.empty((T, 5, 2), dtype=float)
    offense_xy = np.empty((T, 5, 2), dtype=float)
    ball_xyz = np.empty((T, 3), dtype=float)
    game_clock_values = np.empty(T, dtype=float)
    shot_clock_values = np.full(T, np.nan, dtype=float)
    time_values_from_source = []
    block_values = []

    # Validate that the same five IDs stay on each side for the full
    # possession, and collect each frame in chronological possession order.
    for frame_idx, frame_value in enumerate(ordered_frame_values):
        frame = possession_df[possession_df[frame_col] == frame_value]
        players = frame[frame["player_id"] != -1]
        defenders = players[players["team_id"] == defensive_team_id]
        offense = players[players["team_id"] != defensive_team_id]

        frame_defender_ids = np.sort(defenders["player_id"].dropna().astype(int).unique())
        frame_offensive_ids = np.sort(offense["player_id"].dropna().astype(int).unique())
        if not np.array_equal(frame_defender_ids, defender_ids):
            raise ValueError(
                f"Defensive lineup changes within this possession at frame {frame_value}; "
                "the public NPZ schema requires five fixed defender IDs."
            )
        if not np.array_equal(frame_offensive_ids, offensive_ids):
            raise ValueError(
                f"Offensive lineup changes within this possession at frame {frame_value}; "
                "the public NPZ schema requires five fixed offensive IDs."
            )
        if len(defenders) != 5 or len(offense) != 5:
            raise ValueError(
                f"Frame {frame_value} does not contain exactly five defenders and five "
                "offensive players."
            )

        defenders_by_id = defenders.set_index("player_id")
        offense_by_id = offense.set_index("player_id")
        defense_xy[frame_idx] = defenders_by_id.loc[defender_ids, ["x_loc", "y_loc"]].to_numpy(dtype=float)
        offense_xy[frame_idx] = offense_by_id.loc[offensive_ids, ["x_loc", "y_loc"]].to_numpy(dtype=float)

        ball_rows = frame[frame["player_id"] == -1]
        if len(ball_rows) != 1:
            raise ValueError(f"Frame {frame_value} must contain exactly one ball row; found {len(ball_rows)}.")
        ball_row = ball_rows.iloc[0]
        ball_xyz[frame_idx, 0] = float(ball_row["x_loc"])
        ball_xyz[frame_idx, 1] = float(ball_row["y_loc"])
        ball_xyz[frame_idx, 2] = (
            float(ball_row[z_column])
            if z_column is not None and pd.notna(ball_row[z_column])
            else np.nan
        )

        clock_values = pd.to_numeric(frame["game_clock"], errors="coerce").dropna().unique()
        if len(clock_values) != 1:
            raise ValueError(f"Frame {frame_value} has inconsistent or missing game_clock values.")
        game_clock_values[frame_idx] = float(clock_values[0])

        if "shot_clock" in frame.columns:
            shot_values = pd.to_numeric(frame["shot_clock"], errors="coerce").dropna().unique()
            if len(shot_values) > 1:
                raise ValueError(f"Frame {frame_value} has inconsistent shot_clock values.")
            if len(shot_values) == 1:
                shot_clock_values[frame_idx] = float(shot_values[0])

        if "time" in frame.columns:
            time_values = pd.to_numeric(frame["time"], errors="coerce").dropna().unique()
            time_values_from_source.append(float(time_values[0]) if len(time_values) == 1 else np.nan)
        else:
            time_values_from_source.append(np.nan)

        if "block_id" in frame.columns:
            values = frame["block_id"].dropna().unique()
            block_values.append(values[0] if len(values) == 1 else selected_event_id)
        elif "event_id" in frame.columns:
            values = frame["event_id"].dropna().unique()
            block_values.append(values[0] if len(values) == 1 else selected_event_id)
        else:
            block_values.append(selected_event_id)

    # Public-data time is elapsed clip time. Reuse a source `time` vector only
    # when it is complete and strictly increasing in possession order.
    source_times = np.asarray(time_values_from_source, dtype=float)
    if (
        source_times.shape == (T,)
        and np.isfinite(source_times).all()
        and (T <= 1 or np.all(np.diff(source_times) > 0))
    ):
        time_values = source_times
    else:
        time_values = np.arange(T, dtype=float) * dt

    block_ids = np.asarray(block_values)
    if block_ids.dtype.kind == "O":
        # Avoid object arrays so files remain readable with allow_pickle=False.
        try:
            block_ids = pd.to_numeric(pd.Series(block_values), errors="raise").to_numpy()
        except (TypeError, ValueError):
            block_ids = np.asarray([str(value) for value in block_values], dtype=str)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        defense_xy=defense_xy,
        offense_xy=offense_xy,
        ball_xyz=ball_xyz,
        defender_ids=defender_ids.astype(int),
        offensive_ids=offensive_ids.astype(int),
        time=time_values,
        game_clock=game_clock_values,
        shot_clock=shot_clock_values,
        block_id=block_ids,
    )

    return {
        "frames": T,
        "defender_ids": defender_ids,
        "offensive_ids": offensive_ids,
        "path": output_path,
    }


def save_labeled_csv(_):
    # Save both outputs alongside the source data. In public-data mode,
    # *_labeled.csv is output-only; it is deliberately never read at startup.
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = label_file
    player_rows_mask = df_stretch_labeled["player_id"] != -1
    player_data = df_stretch_labeled.loc[player_rows_mask]
    if npz_mode_active:
        labeled_status = player_data.groupby(frame_col).apply(
            lambda frame: (frame.loc[frame["is_defender"], "guards_player_id"] != -1).all()
                          and int(frame["is_defender"].sum()) == 5,
            include_groups=False
        )
    else:
        labeled_status = player_data.groupby(frame_col).apply(
            lambda frame: frame["is_defender"].astype(bool).any() or (frame["guards_player_id"] != -1).any(),
            include_groups=False
        )
    unlabeled_frames = labeled_status[~labeled_status].index.tolist()

    if unlabeled_frames:
        root = tk.Tk()
        root.withdraw()
        answer = messagebox.askyesno(
            "Unlabeled Frames",
            f"There are {len(unlabeled_frames)} unlabeled frames out of {len(frame_times)}.\n\nDo you want to save the CSV anyway?"
        )
        root.destroy()
        if not answer:
            status_text.set_text("CSV save cancelled.")
            fig.canvas.draw_idle()
            return

    try:
        df_to_save = df_stretch_labeled.sort_values([frame_col, "player_id"], ascending=[not npz_mode_active, True]).copy()
        df_to_save = df_to_save.drop(columns=["_frame_idx"], errors="ignore")
        df_to_save.to_csv(output_file, index=False)

        annotation_files = []
        npz_files = []
        if npz_mode_active:
            # Public-data mode remains a single possession, as defined by its NPZ filename.
            annotations = create_possession_annotations(df_stretch_labeled)
            annotations.to_csv(annotation_file, index=False)
            annotation_files.append(annotation_file)
            print(
                f"Saved {len(annotations)} annotation rows "
                f"({len(annotations) // 5} segments) to {annotation_file}"
            )
        else:
            # CSV event data can contain several possessions. A new possession
            # starts whenever the team supplying the five defenders changes.
            possession_runs, ambiguous_frames = identify_csv_possessions(df_stretch_labeled)
            if ambiguous_frames:
                print(
                    f"Warning: skipped {ambiguous_frames} frame(s) where exactly five "
                    "defenders from one team could not be identified."
                )

            for possession_idx, (defensive_team_id, possession_frames) in enumerate(possession_runs):
                this_possession_number = possession_number_int + possession_idx
                this_possession_id = f"{game_id}_P{this_possession_number}_E{event_int:04d}"
                this_npz_dir = output_dir / f"{game_id}_E{event_int:04d}"
                this_npz_dir.mkdir(parents=True, exist_ok=True)
                this_annotation_file = this_npz_dir / f"my_annotations_{this_possession_id}.csv"
                possession_mask = df_stretch_labeled[frame_col].isin(possession_frames)
                possession_df = df_stretch_labeled.loc[possession_mask].copy()
                annotations = create_possession_annotations(
                    possession_df,
                    possession_id_for_output=this_possession_id,
                    defensive_team_id=defensive_team_id,
                    ordered_frame_values=possession_frames,
                )
                # Write even an empty/header-only file: every detected possession
                # gets its own annotation file, even when some matchups are incomplete.
                annotations.to_csv(this_annotation_file, index=False)
                annotation_files.append(this_annotation_file)

                # CSV mode: export the exact possession tracking clip in the
                # same nine-array schema used by public-data NPZ inputs.
                this_npz_dir = output_dir / f"{game_id}_E{event_int:04d}"
                this_npz_file = this_npz_dir / f"{this_possession_id}.npz"
                npz_info = create_public_format_npz_for_csv_possession(
                    possession_df=possession_df,
                    ordered_frame_values=possession_frames,
                    defensive_team_id=defensive_team_id,
                    output_path=this_npz_file,
                    selected_event_id=event_int,
                )
                npz_files.append(this_npz_file)

                print(
                    f"Saved possession {this_possession_id}: {len(annotations)} annotation rows "
                    f"({len(annotations) // 5} segments) to {this_annotation_file}"
                )
                print(
                    f"Saved public-format tracking NPZ with {npz_info['frames']} frames "
                    f"to {this_npz_file}"
                )

            if not possession_runs:
                print(
                    "Warning: no possession could be identified. Ensure each labeled frame "
                    "has exactly five defenders, all belonging to the same team."
                )

        if npz_mode_active:
            status_text.set_text(
                f"Saved: {output_file} | {len(annotation_files)} annotation file(s)"
            )
        else:
            status_text.set_text(
                f"Saved: {output_file} | {len(annotation_files)} annotation file(s) "
                f"and {len(npz_files)} possession NPZ file(s)"
            )
        print(
            f"Saved {len(df_to_save)} labeled rows across "
            f"{df_to_save[frame_col].nunique()} frames to {output_file}"
        )
    except (OSError, ValueError, KeyError) as e:
        status_text.set_text(f"Could not save outputs: {e}")
        print(f"Could not save outputs: {e}")

    fig.canvas.draw_idle()


# ============================================================
# 13. Connect controls and launch
# ============================================================

frame_slider.on_changed(render_frame)
prev_button.on_clicked(go_previous)
next_button.on_clicked(go_next)
next_no_copy_button.on_clicked(go_next_no_copy)
next_10_button.on_clicked(go_next_10)
next_50_button.on_clicked(go_next_50)
if not npz_mode_active:
    mark_def_button.on_clicked(set_player_defender)
assign_button.on_clicked(assign_guard)
clear_button.on_clicked(clear_guard)
if not npz_mode_active:
    team_def_button.on_clicked(lambda _: set_selected_team_defense(True))
    team_off_button.on_clicked(lambda _: set_selected_team_defense(False))
clear_frame_button.on_clicked(clear_current_frame_labels)
clear_future_labels_button.on_clicked(clear_all_future_frame_labels)
save_button.on_clicked(save_labeled_csv)

render_frame()

manager = plt.get_current_fig_manager()
try:
    manager.window.state("zoomed")
except (AttributeError, tk.TclError):
    pass

plt.show()

import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
from matplotlib.widgets import Button, Slider, RadioButtons, TextBox
from matplotlib import pyplot as plt
from tkinter import messagebox
import tkinter as tk
import os

# ============================================================
# 1. Load and prepare tracking data
# ============================================================

traj = pd.read_csv("data/0021500436-tracking.csv")
print("Data rows:", len(traj))

team_map = {"1610612748": ("Miami", "(H)"), "1610612740": ("New Orleans", "(A)")}

event = 543  # Deng 25' 3PT Jump Shot (9 PTS)
#event = 452  # Holiday 2' Jump Bank Shot (9 PTS)
#event = 549  # Wade 16' Fadeaway Jumper (15 PTS)
#event = 556 # MISS Wade 6' Jump Bank Shot
#event = 108 # Davis  Cutting Dunk Shot (4 PTS)
#event = 109 # MISS Whiteside 4' Hook Shot
#event = 200 # SUB: Wade FOR Udrih - same tracking data as event = 201 MISS Dragic 13' Turnaround Jump Shot and event = 202 Davis REBOUND (Off:2 Def:4)
#event = 203 # Whiteside BLOCK (1 BLK),,MISS Davis 16' Jump Shot
#event = 207 # MISS Gordon 25' 3PT Jump Shot
#event = 185
#event = 487
#event = 489
#event = 112
#event = 118
#event = 164
#event = 332


def extract_stretch_of_game(df, event):
    df_stretch = df[df["event_id"] == event].copy()
    df_stretch["team_name"] = df_stretch["team_id"].astype(str).map(lambda x: team_map.get(x, ("Unknown", ""))[0])
    df_stretch["team_order"] = df_stretch["team_name"].map({"Miami": 0, "New Orleans": 1, "Unknown": 2})
    df_stretch = df_stretch.sort_values(["team_order", "player_id", "game_clock"], ascending=[True, True, False])
    return df_stretch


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

        before = before.iloc[0]
        after = after.iloc[0]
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

print("Data rows of event:", len(df_stretch))
print("Game clock max:", df_stretch["game_clock"].max())
print("Game clock min:", df_stretch["game_clock"].min())


# ============================================================
# 2. Validate tracking data
# ============================================================

required_cols = {"game_clock", "player_id", "team_id", "x_loc", "y_loc"}
missing_cols = required_cols - set(df_stretch.columns)

if missing_cols:
    raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

if df_stretch["game_clock"].isna().any():
    raise ValueError("Some rows have missing game-clock values.")

if df_stretch[["x_loc", "y_loc"]].isna().any().any():
    raise ValueError("Some tracking positions are missing.")

ball_mask = df_stretch["player_id"] == -1

frame_checks = df_stretch.groupby("game_clock").agg(rows=("player_id", "size"), balls=("player_id", lambda s: (s == -1).sum()), players=("player_id", lambda s: s[s != -1].nunique()), unique_ids=("player_id", "nunique"))

invalid = frame_checks[
    (frame_checks["players"] != 10) |
    (frame_checks["unique_ids"] - frame_checks["balls"] != 10)
]

if not invalid.empty:raise ValueError(f"Some frames do not contain exactly 10 distinct players.\n" f"Invalid frames:\n{invalid}")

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

df_stretch_smoothed_motion = df_stretch.copy().sort_values(["player_id", "game_clock"], ascending=[True, False])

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
# 4. Initialize frame-specific labels and load saved labels
# ============================================================
label_file = f"data/event_{event}_labeled.csv"
label_cols = ["is_defender", "guards_player_id"]
key_cols = ["game_clock", "player_id"]

# Start from the tracking data without any old label columns
df_stretch_labeled = df_stretch_smoothed_motion.drop(columns=label_cols, errors="ignore").copy()

# Load existing labels if a previously saved file exists
if os.path.exists(label_file):
    saved_labels = pd.read_csv(label_file)

    required_label_cols = key_cols + label_cols
    missing = set(required_label_cols) - set(saved_labels.columns)

    if missing:
        raise ValueError(f"Saved label file is missing columns: {sorted(missing)}")

    saved_labels = saved_labels[required_label_cols].drop_duplicates(subset=key_cols, keep="last").copy()
    saved_labels["is_defender"] = saved_labels["is_defender"].astype(str).str.lower().isin(["true", "1", "yes"])
    saved_labels["guards_player_id"] = pd.to_numeric(saved_labels["guards_player_id"], errors="coerce").fillna(-1).astype(int)

    df_stretch_labeled = df_stretch_labeled.merge(saved_labels, on=key_cols, how="left", validate="one_to_one")
    print(f"Loaded existing labels from {label_file}")
else:
    df_stretch_labeled["is_defender"] = False
    df_stretch_labeled["guards_player_id"] = -1
    print(f"No saved label file found. Starting fresh: {label_file}")

# Fill defaults for frames/players that have not yet been labeled
df_stretch_labeled["is_defender"] = df_stretch_labeled["is_defender"].fillna(False).astype(bool)
df_stretch_labeled["guards_player_id"] = pd.to_numeric(df_stretch_labeled["guards_player_id"], errors="coerce").fillna(-1).astype(int)

# The ball should never be labeled as a defender
ball_mask = df_stretch_labeled["player_id"] == -1
df_stretch_labeled.loc[ball_mask, "is_defender"] = False
df_stretch_labeled.loc[ball_mask, "guards_player_id"] = -1

frame_times = sorted(df_stretch_labeled["game_clock"].unique(), reverse=True)

if len(frame_times) == 0:
    raise ValueError("No valid frames found.")

team_colors = {team_ids[0]: "tab:blue", team_ids[1]: "tab:orange"}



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
    return (df_stretch_labeled["game_clock"] == current_frame_time()) & (df_stretch_labeled["player_id"] == player_id)


# ============================================================
# 7. Render selected frame
# ============================================================

def render_frame(_=None):
    frame_time = current_frame_time()
    frame = df_stretch_labeled[df_stretch_labeled["game_clock"] == frame_time]

    ax.clear()

    for _, row in frame.iterrows():
        pid = row["player_id"]
        is_ball = pid == -1

        if is_ball:
            color, marker, size = "black", "*", 180
        else:
            color, marker, size = team_colors.get(row["team_id"], "gray"), "o", 85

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
    ax.set_title(f"Frame {int(frame_slider.val) + 1}/{len(frame_times)} | Game clock: {frame_time:.2f} | Event {event}")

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

        current_frame = df_stretch_labeled[df_stretch_labeled["game_clock"] == current_time]
        next_frame = df_stretch_labeled[df_stretch_labeled["game_clock"] == next_time]

        # Copy labels only if the entire next frame is unlabeled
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
    current_frame = df_stretch_labeled[df_stretch_labeled["game_clock"] == current_time]
    next_frame = df_stretch_labeled[df_stretch_labeled["game_clock"] == next_time]

    next_frame_labeled = next_frame["is_defender"].fillna(False).astype(bool) | (next_frame["guards_player_id"].fillna(-1) != -1)

    if not next_frame_labeled.any():
        current_frame_players = current_frame.set_index("player_id")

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

        if guard_id != -1 and (guard_id == defender_id or not player_rows(guard_id).any()):
            raise ValueError("Guard ID must be another existing player or -1.")

        mask = current_frame_player_rows(defender_id)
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

        df_stretch_labeled.loc[current_frame_player_rows(defender_id), "guards_player_id"] = -1
        render_frame()

    except ValueError as e:
        status_text.set_text(str(e))
        fig.canvas.draw_idle()

def clear_current_frame_labels(_):
    frame_time = current_frame_time()
    frame_mask = (df_stretch_labeled["game_clock"] == frame_time) & (df_stretch_labeled["player_id"] != -1)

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
        df_stretch_labeled["game_clock"].isin(future_times)
        & (df_stretch_labeled["player_id"] != -1)
    )

    rows_cleared = int(future_mask.sum())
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
    selected_team_label = team_radio.value_selected
    selected_team = team_ids[team_labels.index(selected_team_label)]
    frame_time = current_frame_time()

    team_mask = (df_stretch_labeled["game_clock"] == frame_time) & (df_stretch_labeled["team_id"] == selected_team) & (df_stretch_labeled["player_id"] != -1)
    df_stretch_labeled.loc[team_mask, "is_defender"] = is_defender

    if not is_defender:
        df_stretch_labeled.loc[team_mask, "guards_player_id"] = -1

    render_frame()

# ============================================================
# 12. Save labeled data
# ============================================================


def save_labeled_csv(_):
    output_file = f"event_{event}_labeled.csv"
    player_rows_mask = df_stretch_labeled["player_id"] != -1
    player_data = df_stretch_labeled.loc[player_rows_mask]
    labeled_status = player_data.groupby("game_clock").apply(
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
        df_to_save = df_stretch_labeled.sort_values(["game_clock", "player_id"], ascending=[False, True]).copy()
        df_to_save.to_csv(output_file, index=False)
        status_text.set_text(f"Saved: {output_file}")
        print(f"Saved {len(df_to_save)} rows across {df_to_save['game_clock'].nunique()} frames to {output_file}")
    except OSError as e:
        status_text.set_text(f"Could not save CSV: {e}")
        print(f"Could not save CSV: {e}")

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
mark_def_button.on_clicked(set_player_defender)
assign_button.on_clicked(assign_guard)
clear_button.on_clicked(clear_guard)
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


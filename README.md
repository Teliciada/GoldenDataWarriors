

# Defensive Assignment Model - Basketball Project for the MITxT 2.980x Sports Analytics Course

This project trains two classifiers for defensive matchup prediction and provides the `Model` adapter used by the submission/evaluation environment.

## Project files

- `MITx_2.98x_Model.py` — training, five-fold cross-validation, evaluation, and final model export.
- `MITx_2.98x_Label_Tool.py` — graphical annotation tool for creating and editing defensive matchup labels.
- `assignment_core.py` — shared feature engineering, baseline assignment methods, model inference, and prediction combination. Keep this file alongside `model.py` in the submission package.
- `model.py` — submission adapter. Its public interface is unchanged:
  - `Model.__init__(self, submission_dir)`
  - `Model.predict(self, tracking)`
- `models/` — created by the training script; contains the trained model artifacts.
- `data/` — create this directory and place the labeled event CSV files here.

## 1. Set up the Python environment

Use the same Python environment for training and evaluation where possible. Install the required packages:

```bash
python -m pip install numpy pandas scipy scikit-learn joblib matplotlib
```

If you use Conda, activate your project environment before installing packages or running the commands below.

## 2. Prepare the labeled training data

The model requires labeled tracking data to learn which offensive player each defender is guarding. You can create these labels manually using the graphical annotation tool `MITx_2.98x_Label_Tool.py`.

### 2.1 Configure the annotation tool

The annotation tool supports two input formats: NPZ and CSV.

**Option A: NPZ mode**

Use this mode when your tracking data is stored in an NPZ file.

1. Open `MITx_2.98x_Label_Tool.py`.
2. Set `npz_mode_active = True`.
3. Set `public_data_filepath` to the path of the NPZ file you want to annotate.
4. Run the tool:

   ```bash
   python MITx_2.98x_Label_Tool.py
   ```

In NPZ mode, the tool loads defender and offensive player IDs directly from the NPZ data. The defensive and offensive roles are already defined, so you do not need to assign team roles manually.

**Option B: CSV mode**

Use this mode when your tracking data is stored in CSV files.

1. Open `MITx_2.98x_Label_Tool.py`.
2. Set `npz_mode_active = False`.
3. Configure the following parameters:
   - `traj_filepath`: Path to the tracking data CSV file.
   - `event`: Event or game identifier.
   - `possession_number`: Possession to annotate.
   - `team_map`: Mapping used to identify the teams.
4. Run the tool:

   ```bash
   python MITx_2.98x_Label_Tool.py
   ```

In CSV mode, you must identify which team is defending and which team is attacking using the team selection controls in the graphical interface. Use **Team: Defenders** and **Team: Offense** to assign the respective roles.

### 2.2 Assign defensive matchups

Once the tool is running, the graphical interface displays the basketball court, player positions, and player IDs.

Navigate through the tracking frames using:

- The frame slider to select a specific frame.
- **Previous** and **Next** to move between individual frames.
- **Next 10** and **Next 50** to move forward more quickly.

To label a defensive assignment:

1. Select the defender's player ID.
2. Select the offensive player's ID that the defender is guarding.
3. Click **Assign guard** to save the assignment for the current frame.

Repeat this process for each defender on the court.

If an assignment needs to be removed, use **Clear guard**.

Each defender should be assigned to the offensive player they are actually guarding. Review the assignments across consecutive frames and update them whenever defensive matchups change.

### 2.3 Navigate and copy annotations

The annotation tool provides controls to make labeling consecutive frames more efficient:

- **Next** moves to the next frame and carries assignments forward where appropriate.
- **Next (No Copy)** moves to the next frame without copying the previous assignments.
- **Clear frame** removes annotations from the current frame.
- The future-clearing controls allow annotations to be cleared from subsequent frames when necessary.

When defensive matchups remain unchanged between frames, copying the previous assignments can save time. However, always review the assignments and update them whenever a defender changes the player they are guarding.

### 2.4 Save the labeled data

When the annotations are complete, click **Save Labeled CSV**.

The generated files depend on the selected input mode.

**NPZ mode outputs**

The tool creates:

- A frame-level labeled CSV containing the tracking data and defensive assignment labels.
- A possession-segment annotation CSV.

These files are saved alongside the source NPZ file.

**CSV mode outputs**

The tool creates:

- A frame-level labeled event CSV in the `data/` directory.
- Possession-segment annotation CSV files.
- A public-format tracking NPZ file for each identified possession.

The frame-level labeled CSV files contain the annotations needed for model training.

**Important differences between the modes:**

- NPZ mode starts with a fresh annotation session and does not reload previously saved CSV annotations.
- CSV mode can load existing frame-level labels, allowing you to continue labeling or correct previous annotations.
- NPZ mode uses the source NPZ filename when creating its frame-level labeled CSV. CSV mode generates frame-level labeled event files using the event-based naming convention.

### 2.5 Prepare the files for training

Create a `data` directory next to `MITx_2.98x_Model.py` and put the labeled event files in it.

The training script searches for files matching this exact pattern:

```text
data/event_<number>_labeled.csv
```

For example:

```text
data/
    event_1_labeled.csv
    event_2_labeled.csv
    event_3_labeled.csv
```

The frame-level CSV files generated in CSV mode follow this naming convention and can be used as training input.

If you use NPZ mode, check the generated filename. You may need to rename the frame-level labeled CSV to match the expected `event_<number>_labeled.csv` pattern. Also verify that its column structure matches the format expected by `MITx_2.98x_Model.py`.

The possession-segment annotation CSV files and public-format tracking NPZ files are additional outputs. The training script uses the frame-level labeled event CSV files.

### 2.6 Required CSV columns and labeling format

The CSV data must contain the columns used by the training script:

- `quarter`
- `game_clock`
- `shot_clock`
- `player_id`
- `is_defender`
- `x_loc`
- `y_loc`
- `radius`
- `guards_player_id`

Each frame used to build a possession is expected to contain five defenders and five offensive players, with distinct player IDs. A ball row is identified by `player_id == -1`.

Defender rows use `is_defender` set to a true value (for example `True`, `1`, or `yes`); offensive-player rows use a false value.

`guards_player_id` supplies the defender's ground-truth matchup: it contains the ID of the offensive player the defender is guarding. Unknown assignments can be represented by `-1`.

The script groups frames into possessions using the quarter, game clock, and changes in defensive roles. Check that the input files are labeled consistently and that the game-clock values are numeric and ordered as expected.

Before training, make sure that:

- All required labeled CSV files are in the `data/` directory.
- The files follow the expected naming convention.
- Each frame contains the expected player information.
- Defensive assignments have been reviewed, especially when matchups change.
- The labeled CSV columns match the format expected by the training script.

## 3. Configure and run training

Run the training script from the project root (the directory containing `MITx_2.98x_Model.py`):

```bash
python MITx_2.98x_Model.py
```

The script:

1. Loads all matching labeled event CSV files from `data/`.
2. Builds possession-level tracking inputs and matchup labels.
3. Runs five-fold cross-validation and reports evaluation metrics.
4. Trains the final MLP and Random Forest pipelines using all retained training samples.
5. Saves the trained classifiers in `models/` and an ROC plot in the project root.

The final model files are:

```text
models/defensive_assignment_mlp.joblib
models/defensive_assignment_random_forest.joblib
```

The evaluation plot is written to:

```text
roc_curve.pdf
```

### Random Forest parallelization setting

In `MITx_2.98x_Model.py`, the `RF_PARAMETERS` dictionary controls Random Forest training. If you see the scikit-learn warning about `sklearn.utils.parallel.delayed` and `joblib` workers, set:

```python
"n_jobs": 1,
```

instead of `-1`. This disables parallel fitting and avoids the warning observed in this environment, at the cost of potentially longer training time.

### Training notes

- The script expects at least five retained possessions for its five-fold cross-validation.
- Training fails explicitly if the training labels contain only one class.
- The script overwrites the two model artifact files when it completes a new final training run. Keep a backup if you need to preserve an earlier model.
- Run the script from the project root so its relative `data/`, `models/`, and `roc_curve.pdf` paths resolve correctly.

## 4. Assemble the submission directory

Create a separate directory for the submission. Copy the following files into it:

```text
submission/
    model.py
    assignment_core.py
    config.json
    defensive_assignment_mlp.joblib
    defensive_assignment_random_forest.joblib
```

Copy the two `.joblib` files from the training output directory into the submission folder:

```text
models/defensive_assignment_mlp.joblib
models/defensive_assignment_random_forest.joblib
```

`config.json` must be the configuration file required by the submission/evaluation environment. The current adapter reads this file during initialization. This refactored project does not define or generate its schema, so use the `config.json` supplied by the competition or evaluator rather than inventing a replacement.

Do not rename the model artifact files: `model.py` looks for those exact filenames. Do not omit `assignment_core.py`: `model.py` imports its shared inference functions.

Training CSVs and the training script are not needed in the submission directory unless the evaluator explicitly requests them.

## 5. How the evaluator loads and calls the model

The evaluator should construct the model with the submission directory path:

```python
from model import Model

model = Model(submission_dir)
predictions = model.predict(tracking)
```

The `tracking` object passed to `predict` must provide the tracking arrays and player IDs expected by the model. In particular, the shared inference code uses:

- `defense_xy` — defender coordinates, shaped `(T, 5, 2)`
- `offense_xy` — offensive-player coordinates, shaped `(T, 5, 2)`
- `ball_xyz` — ball coordinates/data, shaped `(T, 3)`
- `offensive_ids` — the five offensive-player IDs, shaped `(5,)`

The prediction result is an array shaped `(T, 5)`: one offensive-player ID for each of the five defenders in each frame. The adapter combines the ideal-defender-location baseline, closest-offensive-player baseline, MLP model, and Random Forest model.

## 6. Pre-submission checks

Before submitting:

1. Confirm both `.joblib` files exist in the submission directory.
2. Confirm `model.py`, `assignment_core.py`, and the evaluator-provided `config.json` are in that same directory.
3. Use the same or compatible versions of Python, scikit-learn, and joblib for training and inference, since the trained pipelines are serialized with joblib.
4. Instantiate `Model` using the submission directory and call `predict` on a representative tracking sample.
5. Check that predictions have shape `(T, 5)` and contain offensive-player IDs valid for the corresponding tracking input.


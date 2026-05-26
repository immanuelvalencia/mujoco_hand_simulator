# Allegro Touch Shape Dataset Simulator

This project uses MuJoCo and the Wonik Allegro hand model to generate grasp data for object recognition by touch. The main research idea is:

1. Spawn a primitive object.
2. Let the Allegro hand grasp it.
3. Record only the joint angles that would also be available from real hardware.
4. Later, compute forward kinematics (FK) from those joint angles and train an AI model to recognize the object shape.

The simulator supports interactive control, visual automated demos, and headless batch data collection.

## Project Information

**Researcher:** Immanuel Jose C. Valencia

**Affiliations:**

- De La Salle University
- National Chin Yi University of Technology
- NCUT Tactile Optimization and User-Centric Haptics (TOUCH) Lab

**Advisers:**

- Dr. Ryan Rhay Vicerra
- Dr. Aaron Raymond See

## Current Design

The dataset is intentionally hardware-friendly.

Logged as training input:

- joint names
- final joint angles
- joint-angle time series during open, close, and hold phases

Kept as labels or metadata:

- object shape
- object size parameters
- grasp success flag
- optional AI prediction from the demo runner

Not logged as model input:

- joint velocities
- actuator values
- MuJoCo contact forces
- object world pose
- fingertip world positions
- body/link world positions

FK should be computed later from the saved joint angles and the robot hand model. This keeps the same data path usable for simulation, the real Allegro hand, or a future custom hand.

## Files

| File | Purpose |
|------|---------|
| `main.py` | Interactive simulator with MuJoCo viewer and optional Tkinter GUI. |
| `visual_demo.py` | Automated visible grasp demo with an AI-recognizer hook. |
| `automate_collection.py` | Headless batch data collector for many shapes/sizes/grasps. |
| `ai_recognizer.py` | Placeholder adapter for the future trained AI model. |
| `data_logger.py` | Saves joint-angle-only JSON samples. |
| `object_generator.py` | Generates primitive-object XML snippets. |
| `scene_builder.py` | Builds the full MuJoCo scene with hand and object. |
| `controls.py` | Hand/object control helpers used by the interactive simulator. |
| `gui.py` | Tkinter control panel for interactive use. |

## Requirements

- Python 3.8+
- MuJoCo Python bindings
- NumPy

Install the Python dependencies:

```bash
pip install mujoco numpy
```

The Allegro hand model must exist at:

```text
mujoco_menagerie/wonik_allegro/right_hand.xml
```

## How To Use It

### 1. Watch An Automated Grasp

Use `visual_demo.py` when you want to see the simulation.

```bash
python visual_demo.py --shape cylinder --variant medium
```

By default, the object is stationary. This is useful while developing because the hand gets a stable object and can form a cleaner grasp.

To let the object move with free-object physics:

```bash
python visual_demo.py --shape cylinder --variant medium --dynamic-object
```

Run repeated visual trials:

```bash
python visual_demo.py --shape sphere --variant large --loop
```

Save the demo grasp as JSON:

```bash
python visual_demo.py --shape box --variant medium --save
```

Saved demo samples go to `demo_grasps/` unless you pass `--output-dir`.

### 2. Collect A Dataset Automatically

Use `automate_collection.py` for headless dataset generation.

Quick smoke test:

```bash
python automate_collection.py --quick
```

Full default batch:

```bash
python automate_collection.py
```

Default batch behavior:

- 9 primitive shapes
- 3 size variants per shape
- 8 grasp trials per variant
- stationary object by default
- object starts at the palm/finger workspace pose `[0.045, 0.0, 0.045]`
- no position jitter by default, so the object stays in the palm
- JSON output in `collected_grasps/`
- manifest written to `collected_grasps/dataset_manifest.json`

Focused batch:

```bash
python automate_collection.py --shapes box sphere cylinder capsule --trials-per-variant 20
```

Dynamic-object batch:

```bash
python automate_collection.py --dynamic-object
```

Watch the automated collector while it saves data:

```bash
python automate_collection.py --quick --gui
```

`--gui` and `--viewer` are aliases. They open the MuJoCo viewer while the collector runs. This is not the manual Tkinter control panel from `main.py`; the collector still controls the hand automatically.

Manually accept or reject each grasp before saving:

```bash
python automate_collection.py --quick --manual-verification
```

Manual verification opens the MuJoCo viewer automatically. After each grasp, a small dialog asks whether to save it. Click **Accept and Save** to write the JSON, **Reject** to skip it, or **Stop** to end the batch.

Useful options:

```bash
python automate_collection.py --dry-run
python automate_collection.py --output-dir my_dataset
python automate_collection.py --seed 42
python automate_collection.py --discard-failures
python automate_collection.py --joint-noise-std 0.002
python automate_collection.py --position-jitter 0.003
python automate_collection.py --gui --viewer-slowdown 2.0
python automate_collection.py --manual-verification --trials-per-variant 5
```

### 3. Run The Interactive Simulator

Use `main.py` when you want manual control. By default it opens two windows:

- the MuJoCo viewer, where the hand and object are simulated
- a Tkinter control panel, where you can change shape, spawn mode, finger targets, hand pose, object pose, object scale, pause/play, reset, and save

```bash
python main.py --shape cylinder
```

Common examples:

```bash
python main.py --shape sphere --radius 0.035
python main.py --shape box --size 0.04 0.04 0.04
python main.py --shape capsule --radius 0.02 --length 0.08
python main.py --shape cylinder --radius 0.03 --length 0.08 --mass 0.1
python main.py --shape disk --radius 0.04 --length 0.008
python main.py --shape ellipsoid --size 0.03 0.04 0.02
```

Run without the Tkinter control panel:

```bash
python main.py --shape cylinder --no-gui
```

In `--no-gui` mode, the MuJoCo viewer still opens and keyboard shortcuts still work. The terminal also prints periodic status updates.

Available `main.py` options:

| Option | Meaning |
|--------|---------|
| `--shape` | Shape to spawn. Defaults to `cylinder`. Choices: `box`, `sphere`, `cylinder`, `capsule`, `ellipsoid`, `cube`, `pipe`, `disk`, `block`, `dumbbell`, `bottle`, `mug`. |
| `--size` | Shape size. Used by `box`, `block`, `ellipsoid`, and `cube`. |
| `--radius` | Radius for `sphere`, `cylinder`, `capsule`, `pipe`, `disk`; cube size fallback. |
| `--length` | Length for `cylinder`, `capsule`, `pipe`; thickness for `disk`. |
| `--mass` | Object mass in kg. |
| `--pos x y z` | Initial object position. |
| `--euler r p y` | Initial object orientation in radians. |
| `--friction slide torsion roll` | MuJoCo friction tuple. |
| `--color r g b a` | Object RGBA color. |
| `--spawn hand` | Spawn object between the fingers. This is the default. |
| `--spawn table` | Spawn object on the table. |
| `--no-gui` | Skip the Tkinter control panel. |

Examples with pose and material settings:

```bash
python main.py --shape cylinder --radius 0.025 --length 0.07 --spawn hand
python main.py --shape box --size 0.04 0.03 0.02 --pos 0.045 0 0.045
python main.py --shape sphere --radius 0.035 --friction 0.9 0.003 0.003
python main.py --shape capsule --radius 0.018 --length 0.08 --color 0.8 0.2 0.2 1
```

Saving from `main.py`:

- press `P` in the MuJoCo viewer, or
- click the save button in the Tkinter panel

Saved files go to `saved_grasps/` and use the same `joint_angles_only_v1` JSON format as the automated collector.

Important note: `main.py` is for manual interactive work. The object is dynamic by default there, but the GUI has a **Fixed in Space** checkbox if you want a stationary object. For repeatable stationary data collection, prefer `visual_demo.py` or `automate_collection.py`, where stationary mode is the default.

## Object Modes

The automated demo and collector support two object modes.

| Mode | Command | Description |
|------|---------|-------------|
| Stationary | default | Object is fixed in space. Best for clean early data and reliable grasps. |
| Dynamic | `--dynamic-object` | Object has a freejoint and can move under physics. More realistic but noisier. |

The recommended first dataset is stationary. Once the classifier works, collect a second dynamic dataset to test robustness.

For automated collection, the object starts in the palm/finger workspace by default at `[0.045, 0.0, 0.045]`, matching the interactive simulator's in-hand spawn preset. Position jitter defaults to `0.0`; only increase `--position-jitter` when you intentionally want off-center grasps.

## Supported Shapes

| Shape | Parameters |
|-------|------------|
| `box` | `size=(x, y, z)` |
| `sphere` | `radius` |
| `cylinder` | `radius`, `length` |
| `capsule` | `radius`, `length` |
| `ellipsoid` | `size=(rx, ry, rz)` |
| `cube` | `size` |
| `pipe` | `radius`, `length` |
| `disk` | `radius`, `thickness` |
| `block` | `size=(x, y, z)` |
| `dumbbell` | generated compound object |
| `bottle` | generated compound object |
| `mug` | generated compound object |

The batch collector currently uses small, medium, and large variants for the primitive shapes. The compound shapes are available in the interactive simulator through `main.py`.

## JSON Dataset Format

Each saved grasp sample uses `joint_angles_only_v1`.

```json
{
  "schema_version": "joint_angles_only_v1",
  "timestamp": "2026-05-27T01:20:43.472516",
  "object": {
    "shape": "cylinder",
    "parameters": {
      "radius": 0.024,
      "length": 0.065
    }
  },
  "joints": {
    "names": [
      "ffj0", "ffj1", "ffj2", "ffj3",
      "mfj0", "mfj1", "mfj2", "mfj3",
      "rfj0", "rfj1", "rfj2", "rfj3",
      "thj0", "thj1", "thj2", "thj3"
    ],
    "angles_rad": [0.0, 0.0, 0.0]
  },
  "metadata": {
    "collector": "automate_collection.py",
    "trial": {
      "success": true
    }
  },
  "time_series": [
    {
      "step": 0,
      "time": 0.0,
      "phase": "open",
      "joints": {
        "names": ["ffj0", "ffj1", "ffj2"],
        "angles_rad": [0.0, 0.0, 0.0]
      }
    }
  ]
}
```

For training, use:

- `joints.angles_rad` for final grasp pose
- `time_series[*].joints.angles_rad` for temporal grasp behavior
- `object.shape` as the label
- `object.parameters` as optional size labels
- `metadata.trial.success` to filter failed grasps

## Forward Kinematics Plan

The logger stores only joint angles. FK should be computed in a separate feature step:

```text
joint angles -> FK using hand model -> palm-relative fingertip positions -> AI features
```

Recommended FK-derived features:

- palm-relative fingertip positions
- fingertip trajectory during closure
- distance between fingertips
- per-finger curl
- final grasp aperture

Use palm-relative geometry rather than world coordinates so the features transfer better between simulation, hardware Allegro, and future custom hands.

## AI Hook

`visual_demo.py` already has a recognizer hook. Until a trained model exists, it uses `DummyShapeRecognizer` and returns `untrained`.

To connect a future model:

```bash
python visual_demo.py --shape cylinder --ai-module my_recognizer.py --model-path model.pkl
```

Your module should provide a `Recognizer` class:

```python
class Recognizer:
    def __init__(self, model_path=None):
        ...

    def predict(self, observation):
        return {
            "label": "cylinder",
            "confidence": 0.91,
            "scores": {
                "sphere": 0.04,
                "cylinder": 0.91
            }
        }
```

The observation passed to `predict()` contains only:

- `schema_version`
- `joint_names`
- `joint_angles_rad`
- `time_series`

## Interactive Controls

### Hand

| Key | Action |
|-----|--------|
| `C` | Close all fingers |
| `O` | Open all fingers |
| `1` / `2` / `3` / `4` | Close index / middle / ring / thumb |
| `5` / `6` / `7` / `8` | Open index / middle / ring / thumb |
| `Q` / `E` | Decrease / increase closing speed |

### Object

| Key | Action |
|-----|--------|
| `W` / `S` | Move object along Y |
| `A` / `D` | Move object along X |
| `Z` / `X` | Move object along Z |
| `I` / `K` | Rotate pitch |
| `J` / `L` | Rotate yaw |
| `U` | Rotate roll |
| `T` | Reset object pose |

### General

| Key | Action |
|-----|--------|
| `P` | Save current joint-angle sample |
| `R` | Reset simulation |
| `ESC` | Exit |

Mouse:

- left-drag moves the object in the XY plane
- scroll changes object Z height
- right-drag rotates the MuJoCo camera

## Output Directories

| Directory | Created By | Contents |
|-----------|------------|----------|
| `saved_grasps/` | `main.py` / interactive save | Manual grasp JSON files. |
| `demo_grasps/` | `visual_demo.py --save` | Visual demo JSON files. |
| `collected_grasps/` | `automate_collection.py` | Batch dataset JSON files and manifest. |

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `MuJoCo Python bindings not found` | Run `pip install mujoco numpy`. |
| Allegro model missing | Check `mujoco_menagerie/wonik_allegro/right_hand.xml`. |
| Viewer does not open | Check display/GPU drivers. Try `--no-viewer` for logic tests. |
| No successful grasps | Use stationary mode first. Increase close/hold steps if needed. |
| Dataset has failed grasps | Filter with `metadata.trial.success` or use `--discard-failures`. |

## Recommended Workflow

1. Run `python visual_demo.py --shape cylinder --variant medium` and watch the in-hand grasp.
2. Run `python automate_collection.py --quick` to verify dataset generation.
3. Collect a small stationary dataset with a few shapes.
4. Build FK features from the saved joint angles.
5. Train the first classifier on stationary data.
6. Add dynamic-object data later for robustness.
7. Reuse the same JSON format on real hardware by recording the same joint names and joint angles.

## License

This simulator uses the Wonik Allegro Hand model from the MuJoCo Menagerie. See `mujoco_menagerie/wonik_allegro/LICENSE` for model licensing.

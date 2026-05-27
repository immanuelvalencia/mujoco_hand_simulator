"""
data_logger.py
--------------
Saves hardware-transfer grasp data to JSON files.

The saved observation is intentionally limited to joint angles because those
are the default signals expected to be available on the real hand. Optional
virtual tactile arrays can be saved when the collector is run with tactile
sensing enabled.
"""

import json
import os
import numpy as np
from datetime import datetime


# Directory where this script lives (project root)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Where to store grasp files
SAVE_DIR = os.path.join(_SCRIPT_DIR, "saved_grasps")


def _ensure_save_dir():
    """Create the saved_grasps/ directory if it doesn't exist."""
    if not os.path.isdir(SAVE_DIR):
        os.makedirs(SAVE_DIR, exist_ok=True)
        print(f"[data_logger] Created directory: {SAVE_DIR}")


def _to_list(arr):
    """Convert numpy arrays (or scalars) to plain Python lists for JSON."""
    if isinstance(arr, np.ndarray):
        return arr.tolist()
    if isinstance(arr, (list, tuple)):
        return [_to_list(v) for v in arr]
    if isinstance(arr, (np.floating, np.integer)):
        return float(arr)
    return arr


def _label_params(shape_params):
    """Keep only object label parameters, not sim-only setup values."""
    if not shape_params:
        return {}
    allowed = {"size", "radius", "length", "thickness", "variant_label", "demo_variant"}
    return {
        key: _to_list(value)
        for key, value in shape_params.items()
        if key in allowed
    }


# ------------------------------------------------------------------ #
#  Main save function                                                 #
# ------------------------------------------------------------------ #

def collect_grasp_data(model, data, shape_name, shape_params=None,
                       extra_metadata=None, time_series=None, tactile=None):
    """Collect the current simulation state into a JSON-serializable dict.
    
    Args:
        model: The MuJoCo model (mujoco.MjModel).
        data: The MuJoCo data (mujoco.MjData).
        shape_name: Name of the current grasped shape.
        shape_params: Dictionary of label parameters such as size/radius/length.
        extra_metadata: Optional batch/trial metadata to include.
        time_series: Optional sequence of observations captured during grasping.
        tactile: Optional tactile observation captured at the final grasp.
    
    Returns:
        Dictionary containing labels/metadata and joint-angle observations.
    """
    import mujoco

    # ---- Gather joint information ---- #
    joint_names = []
    joint_angles = []
    for i in range(model.njnt):
        name = model.joint(i).name
        # Skip the object freejoint (it has 7 qpos values)
        if name == "":
            continue
        jnt = model.joint(i)
        qpos_start = jnt.qposadr[0]
        # Hinge joints have 1 DOF
        if jnt.type[0] == mujoco.mjtJoint.mjJNT_HINGE:
            joint_names.append(name)
            joint_angles.append(float(data.qpos[qpos_start]))

    # ---- Compile everything into one dictionary ---- #
    grasp_data = {
        "schema_version": "joint_angles_tactile_v1" if tactile else "joint_angles_only_v1",
        "timestamp": datetime.now().isoformat(),
        "object": {
            "shape": shape_name,
            "parameters": _label_params(shape_params),
        },
        "joints": {
            "names": joint_names,
            "angles_rad": _to_list(joint_angles),
        },
    }
    if extra_metadata is not None:
        grasp_data["metadata"] = extra_metadata
    if time_series is not None:
        grasp_data["time_series"] = time_series
    if tactile is not None:
        grasp_data["tactile"] = tactile

    return grasp_data


def save_grasp_data(model, data, shape_name, shape_params=None,
                    output_dir=None, filename_prefix="grasp_pose",
                    extra_metadata=None, time_series=None, tactile=None):
    """Save the current simulation state to a JSON file.
    
    Args:
        model: The MuJoCo model (mujoco.MjModel).
        data: The MuJoCo data (mujoco.MjData).
        shape_name: Name of the current grasped shape.
        shape_params: Dictionary of label parameters such as size/radius/length.
        output_dir: Directory to save into. Defaults to saved_grasps/.
        filename_prefix: Prefix for the output JSON filename.
        extra_metadata: Optional batch/trial metadata to include.
        time_series: Optional sequence of observations captured during grasping.
        tactile: Optional tactile observation captured at the final grasp.
    
    Returns:
        The absolute path of the saved JSON file.
    """
    if output_dir is None:
        _ensure_save_dir()
        output_dir = SAVE_DIR
    else:
        os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{filename_prefix}_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)

    grasp_data = collect_grasp_data(
        model=model,
        data=data,
        shape_name=shape_name,
        shape_params=shape_params,
        extra_metadata=extra_metadata,
        time_series=time_series,
        tactile=tactile,
    )

    # ---- Write to JSON ---- #
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(grasp_data, f, indent=2, default=_to_list)

    print(f"\n[data_logger] Grasp saved to: {filepath}")
    print(f"[data_logger]   Joints logged: {len(grasp_data['joints']['names'])}")
    if tactile is not None:
        print(
            "[data_logger]   Tactile taxels: "
            f"{tactile['rows']}x{tactile['cols']} x {len(tactile['fingers'])} fingers"
        )
    return filepath


# ------------------------------------------------------------------ #
#  Quick test (requires a loaded simulation)                          #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    print("data_logger module loaded successfully.")
    print(f"Save directory: {SAVE_DIR}")

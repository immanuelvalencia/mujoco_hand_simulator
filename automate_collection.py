"""
automate_collection.py
----------------------
Headless batch data collection for tactile shape recognition with the Allegro
hand. The script generates primitive object variants, performs repeated grasp
attempts from different object poses, and saves one JSON file per grasp.

Example:
    python automate_collection.py --quick
    python automate_collection.py --trials-per-variant 20 --shapes box sphere cylinder
"""

import argparse
import json
import math
import os
import time
from datetime import datetime

import mujoco
import numpy as np

from controls import FINGER_ACTUATORS, FINGER_CLOSE_TARGETS, FINGER_OPEN_TARGETS
from data_logger import save_grasp_data
from object_generator import get_available_shapes
from scene_builder import build_scene
from tactile_sensors import read_taxel_array, save_tactile_finger_images, tactile_to_image


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "collected_grasps")
PALM_OBJECT_POS = np.array([0.045, 0.0, 0.045], dtype=float)
DEFAULT_POS = PALM_OBJECT_POS
DEFAULT_EULER = np.array([-math.pi / 2.0, 0.0, 0.0], dtype=float)


def _safe_path_part(value):
    text = str(value).strip().lower()
    safe = []
    for char in text:
        if char.isalnum() or char in ("-", "_"):
            safe.append(char)
        else:
            safe.append("_")
    return "".join(safe).strip("_") or "item"


def _euler_to_quat(euler):
    roll, pitch, yaw = euler
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=float)


def _variant(shape, label, **params):
    params = dict(params)
    params["variant_label"] = label
    return {"shape": shape, "label": label, "params": params}


def default_variants(shapes):
    """Return conservative object sizes that fit inside the Allegro hand."""
    catalog = {
        "sphere": [
            _variant("sphere", "small", radius=0.025),
            _variant("sphere", "medium", radius=0.035),
            _variant("sphere", "large", radius=0.045),
        ],
        "cube": [
            _variant("cube", "small", size=0.022),
            _variant("cube", "medium", size=0.032),
            _variant("cube", "large", size=0.042),
        ],
        "box": [
            _variant("box", "small", size=(0.025, 0.020, 0.020)),
            _variant("box", "medium", size=(0.038, 0.026, 0.024)),
            _variant("box", "large", size=(0.050, 0.032, 0.028)),
        ],
        "block": [
            _variant("block", "small", size=(0.040, 0.030, 0.012)),
            _variant("block", "medium", size=(0.055, 0.038, 0.016)),
            _variant("block", "large", size=(0.070, 0.045, 0.020)),
        ],
        "cylinder": [
            _variant("cylinder", "small", radius=0.018, length=0.045),
            _variant("cylinder", "medium", radius=0.024, length=0.065),
            _variant("cylinder", "large", radius=0.030, length=0.085),
        ],
        "capsule": [
            _variant("capsule", "small", radius=0.016, length=0.050),
            _variant("capsule", "medium", radius=0.022, length=0.075),
            _variant("capsule", "large", radius=0.027, length=0.095),
        ],
        "ellipsoid": [
            _variant("ellipsoid", "small", size=(0.022, 0.030, 0.018)),
            _variant("ellipsoid", "medium", size=(0.030, 0.040, 0.024)),
            _variant("ellipsoid", "large", size=(0.038, 0.050, 0.030)),
        ],
        "disk": [
            _variant("disk", "small", radius=0.028, thickness=0.008),
            _variant("disk", "medium", radius=0.038, thickness=0.010),
            _variant("disk", "large", radius=0.048, thickness=0.012),
        ],
        "pipe": [
            _variant("pipe", "small", radius=0.014, length=0.070),
            _variant("pipe", "medium", radius=0.018, length=0.100),
            _variant("pipe", "large", radius=0.022, length=0.130),
        ],
    }

    variants = []
    for shape in shapes:
        if shape in catalog:
            variants.extend(catalog[shape])
    return variants


def parse_args():
    available = get_available_shapes()
    default_shapes = [
        "box", "sphere", "cylinder", "capsule", "ellipsoid",
        "cube", "disk", "block", "pipe",
    ]
    parser = argparse.ArgumentParser(
        description="Automate Allegro hand grasp data collection.",
    )
    parser.add_argument("--shapes", nargs="+", choices=available,
                        default=default_shapes,
                        help="Primitive shapes to collect.")
    parser.add_argument("--trials-per-variant", type=int, default=8,
                        help="Grasp attempts per shape-size variant.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help="Directory for JSON samples and manifest.")
    parser.add_argument("--seed", type=int, default=7,
                        help="Random seed for repeatable batches.")
    parser.add_argument("--open-steps", type=int, default=80,
                        help="Simulation steps with the hand open before grasping.")
    parser.add_argument("--close-steps", type=int, default=700,
                        help="Simulation steps while fingers close.")
    parser.add_argument("--hold-steps", type=int, default=160,
                        help="Simulation steps after closure before saving.")
    parser.add_argument("--sample-every", type=int, default=10,
                        help="Record one time-series observation every N steps.")
    parser.add_argument("--joint-noise-std", type=float, default=0.001,
                        help="Gaussian encoder noise added to observed joint angles.")
    parser.add_argument("--tactile", choices=("none", "taxel"), default="none",
                        help="Optional fingertip tactile logging mode.")
    parser.add_argument("--taxel-rows", type=int, default=8,
                        help="Rows per fingertip tactile array when --tactile taxel is used.")
    parser.add_argument("--taxel-cols", type=int, default=8,
                        help="Columns per fingertip tactile array when --tactile taxel is used.")
    parser.add_argument("--taxel-noise-std", type=float, default=0.0,
                        help="Gaussian noise added to simulated tactile taxel values.")
    parser.add_argument("--position-jitter", type=float, default=0.0,
                        help="Uniform object position jitter in meters on each axis. Defaults to 0 so the object stays in the palm.")
    parser.add_argument("--angle-jitter", type=float, default=math.pi,
                        help="Uniform roll/pitch/yaw jitter range in radians.")
    parser.add_argument("--max-variants", type=int, default=None,
                        help="Limit number of shape-size variants for a shorter run.")
    parser.add_argument("--discard-failures", action="store_true",
                        help="Do not save samples with weak/no object contact.")
    parser.add_argument("--save-failures-as-no-object", action="store_true",
                        help="Save failed grasps with object.shape set to 'no_object'.")
    parser.add_argument("--static", action="store_true",
                        help="Keep the object fixed in space instead of using the default dynamic object.")
    parser.add_argument("--viewer", "--gui", dest="show_viewer",
                        action="store_true",
                        help="Show the MuJoCo viewer while collecting.")
    parser.add_argument("--viewer-slowdown", type=float, default=1.0,
                        help="Multiplier for real-time delay when --viewer/--gui is used.")
    parser.add_argument("--manual-verification", action="store_true",
                        help="Show an Accept/Reject dialog after each grasp. Rejected grasps are not saved.")
    parser.add_argument("--touch-up-steps", type=int, default=250,
                        help="Manual verification Touch Up simulation steps.")
    parser.add_argument("--touch-up-speed", type=float, default=0.04,
                        help="Manual verification Touch Up closing speed.")
    parser.add_argument("--close-more-steps", type=int, default=120,
                        help="Manual verification Close More simulation steps.")
    parser.add_argument("--close-more-speed", type=float, default=0.035,
                        help="Manual verification Close More closing speed.")
    parser.add_argument("--manual-joint-steps", type=int, default=20,
                        help="Simulation steps after a manual verification joint slider move.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the planned variants without running MuJoCo.")
    parser.add_argument("--quick", action="store_true",
                        help="Tiny smoke-test batch.")
    return parser.parse_args()


def _set_object_pose(model, data, pos, euler):
    obj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    if obj_id < 0:
        raise RuntimeError("Scene does not contain a body named 'object'.")

    quat = _euler_to_quat(euler)
    jnt_adr = model.body_jntadr[obj_id]
    if jnt_adr >= 0:
        qpos_adr = model.jnt_qposadr[jnt_adr]
        qvel_adr = model.jnt_dofadr[jnt_adr]
        data.qpos[qpos_adr:qpos_adr + 3] = pos
        data.qpos[qpos_adr + 3:qpos_adr + 7] = quat
        data.qvel[qvel_adr:qvel_adr + 6] = 0.0
    else:
        model.body_pos[obj_id] = pos
        model.body_quat[obj_id] = quat
    mujoco.mj_forward(model, data)


def _set_finger_targets(ctrl_targets, target_map):
    for finger, actuator_ids in FINGER_ACTUATORS.items():
        for act_id, target in zip(actuator_ids, target_map[finger]):
            ctrl_targets[act_id] = target


def _randomized_close_targets(model, rng):
    targets = np.zeros(model.nu)
    for finger, actuator_ids in FINGER_ACTUATORS.items():
        finger_scale = rng.uniform(0.92, 1.08)
        for act_id, base_target in zip(actuator_ids, FINGER_CLOSE_TARGETS[finger]):
            target = base_target * finger_scale + rng.normal(0.0, 0.035)
            if model.actuator_ctrllimited[act_id]:
                low, high = model.actuator_ctrlrange[act_id]
                target = np.clip(target, low, high)
            targets[act_id] = target
    return targets


def _joint_reading(model, data, rng, joint_noise_std):
    names = []
    angles = []
    for act_id in range(model.nu):
        jnt_id = model.actuator_trnid[act_id, 0]
        qpos_adr = model.jnt_qposadr[jnt_id]
        angle = float(data.qpos[qpos_adr])
        names.append(model.joint(jnt_id).name)
        angles.append(float(angle + rng.normal(0.0, joint_noise_std)))
    return {
        "names": names,
        "angles_rad": angles,
    }


def _tactile_reading(model, data, args, rng):
    if args.tactile == "none":
        return None
    return read_taxel_array(
        model=model,
        data=data,
        rows=args.taxel_rows,
        cols=args.taxel_cols,
        noise_std=args.taxel_noise_std,
        rng=rng,
    )


def _save_tactile_preview_images(tactile, output_dir, filename_prefix):
    if tactile is None:
        return {}
    image_dir = os.path.join(output_dir, "tactile_images")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_prefix = f"{filename_prefix}_tactile_{timestamp}"
    return save_tactile_finger_images(
        tactile, image_dir, image_prefix, cell_size=24
    )


def _contact_summary(model, data):
    object_contacts = 0
    object_normal_force = 0.0
    object_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    force = np.zeros(6)

    for i in range(data.ncon):
        contact = data.contact[i]
        body1_id = model.geom(contact.geom1).bodyid[0]
        body2_id = model.geom(contact.geom2).bodyid[0]
        if object_body_id not in (body1_id, body2_id):
            continue
        other_body_id = body2_id if body1_id == object_body_id else body1_id
        other_body_name = model.body(other_body_id).name
        other_geom_id = contact.geom2 if body1_id == object_body_id else contact.geom1
        other_geom_name = model.geom(other_geom_id).name
        if (
            other_body_name in ("world", "table")
            or other_geom_name in ("floor", "tabletop")
            or other_geom_name.startswith("leg_")
        ):
            continue
        mujoco.mj_contactForce(model, data, i, force)
        object_contacts += 1
        object_normal_force += float(np.linalg.norm(force[:3]))

    return {
        "total_contacts": int(data.ncon),
        "object_hand_contacts": int(object_contacts),
        "object_normal_force": float(object_normal_force),
    }


def _object_contact_fingers(model, data):
    """Return Allegro finger numbers currently contacting the object."""
    object_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    finger_prefixes = {1: "ff", 2: "mf", 3: "rf", 4: "th"}
    touching = set()

    for i in range(data.ncon):
        contact = data.contact[i]
        body1_id = model.geom(contact.geom1).bodyid[0]
        body2_id = model.geom(contact.geom2).bodyid[0]
        if object_body_id not in (body1_id, body2_id):
            continue
        other_body_id = body2_id if body1_id == object_body_id else body1_id
        other_body_name = model.body(other_body_id).name
        for finger, prefix in finger_prefixes.items():
            if other_body_name.startswith(prefix):
                touching.add(finger)
    return touching


def touch_up_grasp(model, data, viewer, args, rng, time_series):
    """Try to close non-contacting fingers and update the visible grasp."""
    touching = _object_contact_fingers(model, data)
    targets = data.ctrl[:model.nu].copy()

    for finger, actuator_ids in FINGER_ACTUATORS.items():
        if finger in touching:
            continue
        for act_id, close_target in zip(actuator_ids, FINGER_CLOSE_TARGETS[finger]):
            target = max(float(targets[act_id]), float(close_target))
            if model.actuator_ctrllimited[act_id]:
                low, high = model.actuator_ctrlrange[act_id]
                target = float(np.clip(target, low, high))
            targets[act_id] = target

    start_step = 0
    if time_series:
        start_step = int(time_series[-1]["step"]) + 1

    for i in range(args.touch_up_steps):
        data.ctrl[:model.nu] += args.touch_up_speed * (targets - data.ctrl[:model.nu])
        if not _step(model, data, viewer, args):
            return None, _contact_summary(model, data)
        step = start_step + i
        if step % args.sample_every == 0:
            time_series.append(
                _observe(model, data, rng, args, step, "touch_up")
            )

    contacts = _contact_summary(model, data)
    success = contacts["object_hand_contacts"] >= 2 and contacts["object_normal_force"] > 0.02
    return success, contacts


def close_more_grasp(model, data, viewer, args, rng, time_series):
    """Move every finger further toward the closing posture."""
    targets = data.ctrl[:model.nu].copy()
    for finger, actuator_ids in FINGER_ACTUATORS.items():
        for act_id, close_target in zip(actuator_ids, FINGER_CLOSE_TARGETS[finger]):
            target = max(float(targets[act_id]), float(close_target))
            if model.actuator_ctrllimited[act_id]:
                low, high = model.actuator_ctrlrange[act_id]
                target = float(np.clip(target, low, high))
            targets[act_id] = target

    start_step = 0
    if time_series:
        start_step = int(time_series[-1]["step"]) + 1

    for i in range(args.close_more_steps):
        data.ctrl[:model.nu] += args.close_more_speed * (targets - data.ctrl[:model.nu])
        if not _step(model, data, viewer, args):
            return None, _contact_summary(model, data)
        step = start_step + i
        if step % args.sample_every == 0:
            time_series.append(
                _observe(model, data, rng, args, step, "close_more")
            )

    contacts = _contact_summary(model, data)
    success = contacts["object_hand_contacts"] >= 2 and contacts["object_normal_force"] > 0.02
    return success, contacts


def _observe(model, data, rng, args, step, phase):
    observation = {
        "step": int(step),
        "time": float(data.time),
        "phase": phase,
        "joints": _joint_reading(model, data, rng, args.joint_noise_std),
    }
    tactile = _tactile_reading(model, data, args, rng)
    if tactile is not None:
        observation["tactile"] = tactile
    return observation


def _random_trial_pose(rng, position_jitter, angle_jitter):
    pos = DEFAULT_POS.copy()
    pos += rng.uniform(-position_jitter, position_jitter, size=3)

    euler = DEFAULT_EULER.copy()
    euler += rng.uniform(-angle_jitter, angle_jitter, size=3)
    return pos, euler


def _step(model, data, viewer, args):
    if viewer is not None and not viewer.is_running():
        return False

    started = time.time()
    mujoco.mj_step(model, data)

    if viewer is not None:
        viewer.sync()
        delay = (model.opt.timestep * args.viewer_slowdown) - (time.time() - started)
        if delay > 0:
            time.sleep(delay)
    return True


def run_trial(model, data, rng, args, viewer=None):
    mujoco.mj_resetData(model, data)

    open_targets = np.zeros(model.nu)
    _set_finger_targets(open_targets, FINGER_OPEN_TARGETS)
    data.ctrl[:model.nu] = open_targets

    pos, euler = _random_trial_pose(rng, args.position_jitter, args.angle_jitter)
    _set_object_pose(model, data, pos, euler)

    time_series = []
    step = 0

    for _ in range(args.open_steps):
        if not _step(model, data, viewer, args):
            return None, None, None
        if step % args.sample_every == 0:
            time_series.append(_observe(model, data, rng, args, step, "open"))
        step += 1

    close_targets = _randomized_close_targets(model, rng)
    speed = float(rng.uniform(0.012, 0.045))

    for _ in range(args.close_steps):
        data.ctrl[:model.nu] += speed * (close_targets - data.ctrl[:model.nu])
        if not _step(model, data, viewer, args):
            return None, None, None
        if step % args.sample_every == 0:
            time_series.append(_observe(model, data, rng, args, step, "close"))
        step += 1

    for _ in range(args.hold_steps):
        data.ctrl[:model.nu] += speed * (close_targets - data.ctrl[:model.nu])
        if not _step(model, data, viewer, args):
            return None, None, None
        if step % args.sample_every == 0:
            time_series.append(_observe(model, data, rng, args, step, "hold"))
        step += 1

    contacts = _contact_summary(model, data)
    success = contacts["object_hand_contacts"] >= 2 and contacts["object_normal_force"] > 0.02
    trial_metadata = {
        "joint_noise_std": float(args.joint_noise_std),
        "success": bool(success),
        "success_rule": "object_hand_contacts >= 2 and object_normal_force > 0.02",
        "steps": {
            "open": args.open_steps,
            "close": args.close_steps,
            "hold": args.hold_steps,
            "sample_every": args.sample_every,
        },
    }
    return success, trial_metadata, time_series


def manual_verification_prompt(
    shape, variant_label, trial_index, success, save_shape_name,
    model, data, viewer, args, rng, time_series,
):
    """Ask the user whether to save the currently visible grasp."""
    import tkinter as tk
    from PIL import ImageTk

    result = {
        "choice": "reject",
        "success": success,
        "save_shape_name": save_shape_name,
        "touch_up_count": 0,
        "close_more_count": 0,
        "manual_joint_count": 0,
    }

    root = tk.Tk()
    root.title("Verify Grasp")
    root.attributes("-topmost", True)
    root.resizable(False, False)

    frame = tk.Frame(root, padx=18, pady=16)
    frame.pack(fill="both", expand=True)
    message_var = tk.StringVar()
    status_label = tk.Label(frame, textvariable=message_var, justify="left", font=("Segoe UI", 10))
    status_label.pack(
        anchor="w", pady=(0, 14)
    )

    tactile_frame = tk.Frame(frame)
    tactile_image_label = tk.Label(tactile_frame)
    tactile_summary_var = tk.StringVar()
    tactile_summary_label = tk.Label(
        tactile_frame, textvariable=tactile_summary_var,
        justify="left", font=("Segoe UI", 9), fg="#4b5563"
    )
    tactile_photo = {"image": None}
    if args.tactile == "taxel":
        tactile_frame.pack(anchor="w", pady=(0, 14))
        tactile_image_label.pack(anchor="w")
        tactile_summary_label.pack(anchor="w", pady=(4, 0))

    joint_frame = tk.LabelFrame(frame, text="  Joint Controls  ", padx=8, pady=6)
    joint_frame.pack(fill="x", pady=(0, 14))
    joint_vars = {}
    joint_syncing = {"active": False}

    buttons = tk.Frame(frame)
    buttons.pack(fill="x")

    def choose(choice):
        result["choice"] = choice
        root.destroy()

    def apply_success_policy(new_success):
        result["success"] = bool(new_success)
        if new_success:
            result["save_shape_name"] = shape
        elif args.save_failures_as_no_object:
            result["save_shape_name"] = "no_object"
        else:
            result["save_shape_name"] = shape

    def sync_joint_sliders():
        if not joint_vars:
            return
        joint_syncing["active"] = True
        for act_id, var in joint_vars.items():
            var.set(round(float(data.ctrl[act_id]), 3))
        joint_syncing["active"] = False

    def step_after_manual_joint_move():
        start_step = 0
        if time_series:
            start_step = int(time_series[-1]["step"]) + 1
        for i in range(args.manual_joint_steps):
            if not _step(model, data, viewer, args):
                return False
            step = start_step + i
            if step % args.sample_every == 0:
                time_series.append(
                    _observe(model, data, rng, args, step, "manual_joint")
                )
        return True

    def on_joint_slider(act_id, value):
        if joint_syncing["active"]:
            return
        target = float(value)
        if model.actuator_ctrllimited[act_id]:
            low, high = model.actuator_ctrlrange[act_id]
            target = float(np.clip(target, low, high))
        data.ctrl[act_id] = target
        if not step_after_manual_joint_move():
            choose("stop")
            return
        contacts = _contact_summary(model, data)
        new_success = (
            contacts["object_hand_contacts"] >= 2
            and contacts["object_normal_force"] > 0.02
        )
        result["manual_joint_count"] += 1
        apply_success_policy(new_success)
        refresh_message()

    def build_joint_controls():
        finger_info = [
            (3, "Ring"),
            (2, "Middle"),
            (1, "Index"),
            (4, "Thumb"),
        ]
        for col, (finger, label) in enumerate(finger_info):
            group = tk.LabelFrame(joint_frame, text=label, padx=5, pady=4)
            group.grid(row=0, column=col, sticky="nsew", padx=3)
            joint_frame.columnconfigure(col, weight=1)
            for local_index, act_id in enumerate(FINGER_ACTUATORS[finger]):
                row = tk.Frame(group)
                row.pack(fill="x", pady=1)
                jnt_id = model.actuator_trnid[act_id, 0]
                jnt_name = model.joint(jnt_id).name or f"J{local_index}"
                tk.Label(row, text=jnt_name, width=5, anchor="w").pack(side="left")
                if model.actuator_ctrllimited[act_id]:
                    low, high = model.actuator_ctrlrange[act_id]
                else:
                    low, high = -0.5, 1.7
                var = tk.DoubleVar(value=float(data.ctrl[act_id]))
                joint_vars[act_id] = var
                tk.Scale(
                    row, from_=float(low), to=float(high), resolution=0.02,
                    orient="horizontal", variable=var, length=130,
                    showvalue=True,
                    command=lambda v, a=act_id: on_joint_slider(a, v),
                ).pack(side="left", fill="x", expand=True)

    def refresh_tactile_preview():
        if args.tactile != "taxel":
            return
        tactile = _tactile_reading(model, data, args, rng)
        preview_cell_size = max(12, min(26, 220 // max(args.taxel_rows, args.taxel_cols)))
        image = tactile_to_image(tactile, cell_size=preview_cell_size)
        if image is None:
            tactile_summary_var.set("No tactile preview available.")
            return
        tactile_photo["image"] = ImageTk.PhotoImage(image)
        tactile_image_label.config(image=tactile_photo["image"])
        tactile_summary_var.set(
            "Tactile preview: ring, middle, index, thumb. "
            f"Active taxels: {tactile['active_taxels']}, "
            f"total force: {tactile['total_force']:.3f} N"
        )

    def refresh_message():
        current_success = result["success"]
        current_shape = result["save_shape_name"]
        status = "passed auto-check" if current_success else "failed auto-check"
        if current_success:
            label_note = f"\nSave label: {current_shape}"
            prompt = "Save this grasp?"
        elif current_shape == "no_object":
            label_note = (
                "\n\nFAILED GRASP"
                "\nAccept will save this sample as: no_object"
                f"\nOriginal attempted shape: {shape}"
                "\nUse Touch Up first if you want to try rescuing it."
            )
            prompt = "Save this failed grasp as no_object?"
        else:
            label_note = (
                "\n\nFAILED GRASP"
                "\nNo-object saving is OFF."
                f"\nAccept will save this sample as: {current_shape}"
                "\nReject will skip this sample."
            )
            prompt = "Save this failed grasp?"
        touch_note = ""
        if result["touch_up_count"]:
            touch_note = f"\nTouch Up attempts: {result['touch_up_count']}"
        if result["close_more_count"]:
            touch_note += f"\nClose More attempts: {result['close_more_count']}"
        if result["manual_joint_count"]:
            touch_note += f"\nJoint slider moves: {result['manual_joint_count']}"

        message_var.set(
            f"Shape: {shape}\n"
            f"Variant: {variant_label}\n"
            f"Trial: {trial_index}\n"
            f"Status: {status}"
            f"{label_note}"
            f"{touch_note}\n\n"
            f"{prompt}"
        )

        if not current_success and current_shape == "no_object":
            accept_button.config(text="Accept as No Object")
            status_label.config(fg="#8a4b00")
        else:
            accept_button.config(text="Accept and Save")
            status_label.config(fg="#000000")
        sync_joint_sliders()
        refresh_tactile_preview()

    def do_touch_up():
        status_label.config(fg="#555555")
        message_var.set(message_var.get() + "\n\nTouching up non-contacting fingers...")
        root.update_idletasks()

        new_success, contacts = touch_up_grasp(model, data, viewer, args, rng, time_series)
        if new_success is None:
            choose("stop")
            return

        result["touch_up_count"] += 1
        apply_success_policy(new_success)

        print(
            "[collector] touch-up "
            f"success={new_success} "
            f"contacts={contacts['object_hand_contacts']} "
            f"force={contacts['object_normal_force']:.3f}"
        )
        status_label.config(fg="#000000")
        refresh_message()

    def do_close_more():
        status_label.config(fg="#555555")
        message_var.set(message_var.get() + "\n\nMoving all fingers closer...")
        root.update_idletasks()

        new_success, contacts = close_more_grasp(model, data, viewer, args, rng, time_series)
        if new_success is None:
            choose("stop")
            return

        result["close_more_count"] += 1
        apply_success_policy(new_success)

        print(
            "[collector] close-more "
            f"success={new_success} "
            f"contacts={contacts['object_hand_contacts']} "
            f"force={contacts['object_normal_force']:.3f}"
        )
        status_label.config(fg="#000000")
        refresh_message()

    accept_button = tk.Button(
        buttons, text="Accept and Save", width=18,
        command=lambda: choose("accept")
    )
    accept_button.pack(side="left", padx=(0, 8))
    tk.Button(
        buttons, text="Touch Up", width=10,
        command=do_touch_up
    ).pack(side="left", padx=(0, 8))
    tk.Button(
        buttons, text="Close More", width=12,
        command=do_close_more
    ).pack(side="left", padx=(0, 8))
    tk.Button(
        buttons, text="Reject", width=10,
        command=lambda: choose("reject")
    ).pack(side="left", padx=(0, 8))
    tk.Button(
        buttons, text="Stop", width=10,
        command=lambda: choose("stop")
    ).pack(side="left")

    build_joint_controls()
    root.protocol("WM_DELETE_WINDOW", lambda: choose("reject"))
    refresh_message()
    root.mainloop()
    return result


def _randomized_physics_params(params, rng, fixed_object):
    params = dict(params)
    params.pop("variant_label", None)
    params["mass"] = float(rng.uniform(0.035, 0.110))
    params["friction"] = (
        float(rng.uniform(0.55, 1.10)),
        float(rng.uniform(0.001, 0.006)),
        float(rng.uniform(0.001, 0.006)),
    )
    params["pos"] = tuple(DEFAULT_POS)
    params["euler"] = tuple(DEFAULT_EULER)
    params["is_fixed"] = bool(fixed_object)
    return params


def main():
    args = parse_args()
    if args.manual_verification:
        args.show_viewer = True

    if args.quick:
        args.shapes = ["sphere", "cylinder"]
        args.trials_per_variant = 1
        args.max_variants = None
        args.open_steps = 30
        args.close_steps = 90
        args.hold_steps = 30
        args.sample_every = 15

    variants = default_variants(args.shapes)
    if args.quick:
        variants = [variant for variant in variants if variant["label"] == "medium"]
    if args.max_variants is not None:
        variants = variants[:args.max_variants]

    total_trials = len(variants) * args.trials_per_variant
    print(f"[collector] Variants: {len(variants)}")
    print(f"[collector] Trials:   {total_trials}")
    print(f"[collector] Output base: {args.output_dir}")
    print(f"[collector] Palm object position: {PALM_OBJECT_POS.tolist()}")
    print(f"[collector] Position jitter: {args.position_jitter}")
    print(f"[collector] Tactile mode: {args.tactile}")
    print(f"[collector] Object mode: {'static' if args.static else 'dynamic'}")

    if args.dry_run:
        for i, variant in enumerate(variants):
            print(f"  {i:03d}: {variant['shape']}:{variant['label']} {variant['params']}")
        return

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir = os.path.abspath(os.path.join(args.output_dir, run_id))
    os.makedirs(run_dir, exist_ok=True)
    print(f"[collector] Run folder: {run_dir}")

    rng = np.random.default_rng(args.seed)
    saved = 0
    failed = 0
    skipped = 0
    rejected = 0
    records = []
    stop_requested = False

    for variant_index, variant in enumerate(variants):
        if stop_requested:
            break

        fixed_object = args.static
        object_params = _randomized_physics_params(
            variant["params"], rng, fixed_object=fixed_object
        )
        scene_path = build_scene(shape=variant["shape"], **object_params)
        model = mujoco.MjModel.from_xml_path(scene_path)
        data = mujoco.MjData(model)
        viewer = None

        try:
            if args.show_viewer:
                from mujoco import viewer as mujoco_viewer
                viewer = mujoco_viewer.launch_passive(model, data)
                print("[collector] Viewer open. Close it to stop collection.")

            for trial_index in range(args.trials_per_variant):
                success, trial_metadata, time_series = run_trial(
                    model, data, rng, args, viewer=viewer
                )
                if success is None:
                    stop_requested = True
                    break

                save_shape_name = variant["shape"]
                if not success:
                    failed += 1
                    if args.discard_failures:
                        skipped += 1
                        continue
                    if args.save_failures_as_no_object:
                        save_shape_name = "no_object"

                if args.manual_verification:
                    verification = manual_verification_prompt(
                        shape=variant["shape"],
                        variant_label=variant["label"],
                        trial_index=trial_index,
                        success=success,
                        save_shape_name=save_shape_name,
                        model=model,
                        data=data,
                        viewer=viewer,
                        args=args,
                        rng=rng,
                        time_series=time_series,
                    )
                    choice = verification["choice"]
                    success = verification["success"]
                    save_shape_name = verification["save_shape_name"]
                    trial_metadata["success"] = bool(success)
                    trial_metadata["manual_touch_up_count"] = verification["touch_up_count"]
                    trial_metadata["manual_close_more_count"] = verification["close_more_count"]
                    trial_metadata["manual_joint_slider_count"] = verification["manual_joint_count"]
                    if choice == "stop":
                        stop_requested = True
                        break
                    if choice == "reject":
                        rejected += 1
                        print(
                            f"[collector] rejected "
                            f"{variant['shape']}:{variant['label']} trial={trial_index}"
                        )
                        continue

                prefix = f"{variant['shape']}_{variant['label']}_trial{trial_index:04d}"
                grasp_folder = (
                    f"{saved + 1:04d}_"
                    f"{_safe_path_part(variant['shape'])}_"
                    f"{_safe_path_part(variant['label'])}_"
                    f"trial{trial_index:04d}"
                )
                grasp_dir = os.path.abspath(os.path.join(run_dir, grasp_folder))
                os.makedirs(grasp_dir, exist_ok=True)

                final_tactile = _tactile_reading(model, data, args, rng)
                tactile_image_paths = {}
                if args.manual_verification and final_tactile is not None:
                    tactile_image_paths = _save_tactile_preview_images(
                        final_tactile, grasp_dir, prefix
                    )

                metadata = {
                    "collector": "automate_collection.py",
                    "batch_time": datetime.now().isoformat(),
                    "seed": args.seed,
                    "variant_index": variant_index,
                    "trial_index": trial_index,
                    "variant_label": variant["label"],
                    "original_shape": variant["shape"],
                    "saved_shape": save_shape_name,
                    "run_id": run_id,
                    "run_dir": run_dir,
                    "grasp_dir": grasp_dir,
                    "failure_label_policy": (
                        "no_object" if (not success and args.save_failures_as_no_object)
                        else "original_shape"
                    ),
                    "tactile": {
                        "mode": args.tactile,
                        "taxel_rows": args.taxel_rows,
                        "taxel_cols": args.taxel_cols,
                        "taxel_noise_std": args.taxel_noise_std,
                        "image_paths": tactile_image_paths,
                        "image_saved": bool(tactile_image_paths),
                    },
                    "trial": trial_metadata,
                }
                path = save_grasp_data(
                    model=model,
                    data=data,
                    shape_name=save_shape_name,
                    shape_params=object_params,
                    output_dir=grasp_dir,
                    filename_prefix=prefix,
                    extra_metadata=metadata,
                    time_series=time_series,
                    tactile=final_tactile,
                )
                saved += 1
                records.append({
                    "path": path,
                    "grasp_dir": grasp_dir,
                    "shape": save_shape_name,
                    "original_shape": variant["shape"],
                    "variant_label": variant["label"],
                    "trial_index": trial_index,
                    "success": success,
                    "tactile_image_paths": tactile_image_paths,
                })
                print(
                    f"[collector] {saved:04d}/{total_trials:04d} "
                    f"{variant['shape']}:{variant['label']} trial={trial_index} "
                    f"success={success}"
                )
        finally:
            if viewer is not None:
                viewer.close()

    manifest = {
        "created_at": datetime.now().isoformat(),
        "run_id": run_id,
        "seed": args.seed,
        "requested_trials": total_trials,
        "saved_trials": saved,
        "failed_trials": failed,
        "skipped_trials": skipped,
        "rejected_trials": rejected,
        "output_base_dir": os.path.abspath(args.output_dir),
        "run_dir": run_dir,
        "records": records,
    }
    manifest_path = os.path.join(run_dir, "dataset_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[collector] Manifest: {manifest_path}")
    print(f"[collector] Saved={saved} Failed={failed} Skipped={skipped} Rejected={rejected}")


if __name__ == "__main__":
    main()

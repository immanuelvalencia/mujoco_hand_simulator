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


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "collected_grasps")
PALM_OBJECT_POS = np.array([0.045, 0.0, 0.045], dtype=float)
DEFAULT_POS = PALM_OBJECT_POS
DEFAULT_EULER = np.array([-math.pi / 2.0, 0.0, 0.0], dtype=float)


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
    parser.add_argument("--position-jitter", type=float, default=0.0,
                        help="Uniform object position jitter in meters on each axis. Defaults to 0 so the object stays in the palm.")
    parser.add_argument("--angle-jitter", type=float, default=math.pi,
                        help="Uniform roll/pitch/yaw jitter range in radians.")
    parser.add_argument("--max-variants", type=int, default=None,
                        help="Limit number of shape-size variants for a shorter run.")
    parser.add_argument("--discard-failures", action="store_true",
                        help="Do not save samples with weak/no object contact.")
    parser.add_argument("--fixed-object", action="store_true",
                        help="Keep the object fixed in space. This is now the default.")
    parser.add_argument("--dynamic-object", action="store_true",
                        help="Give the object a freejoint so it can move during grasping.")
    parser.add_argument("--viewer", "--gui", dest="show_viewer",
                        action="store_true",
                        help="Show the MuJoCo viewer while collecting.")
    parser.add_argument("--viewer-slowdown", type=float, default=1.0,
                        help="Multiplier for real-time delay when --viewer/--gui is used.")
    parser.add_argument("--manual-verification", action="store_true",
                        help="Show an Accept/Reject dialog after each grasp. Rejected grasps are not saved.")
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


def _observe(model, data, rng, joint_noise_std, step, phase):
    return {
        "step": int(step),
        "time": float(data.time),
        "phase": phase,
        "joints": _joint_reading(model, data, rng, joint_noise_std),
    }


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
            time_series.append(_observe(model, data, rng, args.joint_noise_std, step, "open"))
        step += 1

    close_targets = _randomized_close_targets(model, rng)
    speed = float(rng.uniform(0.012, 0.045))

    for _ in range(args.close_steps):
        data.ctrl[:model.nu] += speed * (close_targets - data.ctrl[:model.nu])
        if not _step(model, data, viewer, args):
            return None, None, None
        if step % args.sample_every == 0:
            time_series.append(_observe(model, data, rng, args.joint_noise_std, step, "close"))
        step += 1

    for _ in range(args.hold_steps):
        data.ctrl[:model.nu] += speed * (close_targets - data.ctrl[:model.nu])
        if not _step(model, data, viewer, args):
            return None, None, None
        if step % args.sample_every == 0:
            time_series.append(_observe(model, data, rng, args.joint_noise_std, step, "hold"))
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


def manual_verification_prompt(shape, variant_label, trial_index, success):
    """Ask the user whether to save the currently visible grasp."""
    import tkinter as tk

    result = {"choice": "reject"}

    root = tk.Tk()
    root.title("Verify Grasp")
    root.attributes("-topmost", True)
    root.resizable(False, False)

    status = "passed auto-check" if success else "failed auto-check"
    message = (
        f"Shape: {shape}\n"
        f"Variant: {variant_label}\n"
        f"Trial: {trial_index}\n"
        f"Status: {status}\n\n"
        "Save this grasp?"
    )

    frame = tk.Frame(root, padx=18, pady=16)
    frame.pack(fill="both", expand=True)
    tk.Label(frame, text=message, justify="left", font=("Segoe UI", 10)).pack(
        anchor="w", pady=(0, 14)
    )

    buttons = tk.Frame(frame)
    buttons.pack(fill="x")

    def choose(choice):
        result["choice"] = choice
        root.destroy()

    tk.Button(
        buttons, text="Accept and Save", width=16,
        command=lambda: choose("accept")
    ).pack(side="left", padx=(0, 8))
    tk.Button(
        buttons, text="Reject", width=10,
        command=lambda: choose("reject")
    ).pack(side="left", padx=(0, 8))
    tk.Button(
        buttons, text="Stop", width=10,
        command=lambda: choose("stop")
    ).pack(side="left")

    root.protocol("WM_DELETE_WINDOW", lambda: choose("reject"))
    root.mainloop()
    return result["choice"]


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
    print(f"[collector] Output:   {args.output_dir}")
    print(f"[collector] Palm object position: {PALM_OBJECT_POS.tolist()}")
    print(f"[collector] Position jitter: {args.position_jitter}")

    if args.dry_run:
        for i, variant in enumerate(variants):
            print(f"  {i:03d}: {variant['shape']}:{variant['label']} {variant['params']}")
        return

    os.makedirs(args.output_dir, exist_ok=True)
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

        fixed_object = args.fixed_object or not args.dynamic_object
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

                if not success:
                    failed += 1
                    if args.discard_failures:
                        skipped += 1
                        continue

                if args.manual_verification:
                    choice = manual_verification_prompt(
                        shape=variant["shape"],
                        variant_label=variant["label"],
                        trial_index=trial_index,
                        success=success,
                    )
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

                metadata = {
                    "collector": "automate_collection.py",
                    "batch_time": datetime.now().isoformat(),
                    "seed": args.seed,
                    "variant_index": variant_index,
                    "trial_index": trial_index,
                    "variant_label": variant["label"],
                    "trial": trial_metadata,
                }
                prefix = f"{variant['shape']}_{variant['label']}_trial{trial_index:04d}"
                path = save_grasp_data(
                    model=model,
                    data=data,
                    shape_name=variant["shape"],
                    shape_params=object_params,
                    output_dir=args.output_dir,
                    filename_prefix=prefix,
                    extra_metadata=metadata,
                    time_series=time_series,
                )
                saved += 1
                records.append({
                    "path": path,
                    "shape": variant["shape"],
                    "variant_label": variant["label"],
                    "trial_index": trial_index,
                    "success": success,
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
        "seed": args.seed,
        "requested_trials": total_trials,
        "saved_trials": saved,
        "failed_trials": failed,
        "skipped_trials": skipped,
        "rejected_trials": rejected,
        "output_dir": os.path.abspath(args.output_dir),
        "records": records,
    }
    manifest_path = os.path.join(args.output_dir, "dataset_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[collector] Manifest: {manifest_path}")
    print(f"[collector] Saved={saved} Failed={failed} Skipped={skipped} Rejected={rejected}")


if __name__ == "__main__":
    main()

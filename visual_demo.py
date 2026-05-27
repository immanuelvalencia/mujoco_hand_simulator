"""
visual_demo.py
--------------
Watch an automated Allegro grasp in MuJoCo and run a pluggable recognizer on
the resulting joint/contact observation.

Examples:
    python visual_demo.py --shape cylinder
    python visual_demo.py --shape sphere --variant large --loop
    python visual_demo.py --shape box --ai-module my_recognizer.py --model-path model.pkl
"""

import argparse
import math
import time
from datetime import datetime

import mujoco
import numpy as np

from ai_recognizer import build_ai_observation, load_recognizer
from automate_collection import (
    DEFAULT_EULER,
    DEFAULT_POS,
    PALM_OBJECT_POS,
    _contact_summary,
    _observe,
    _random_trial_pose,
    _randomized_close_targets,
    _randomized_physics_params,
    _set_finger_targets,
    _set_object_pose,
    _tactile_reading,
    default_variants,
)
from controls import FINGER_OPEN_TARGETS
from data_logger import save_grasp_data
from object_generator import get_available_shapes
from scene_builder import build_scene


def parse_args():
    parser = argparse.ArgumentParser(description="Visual Allegro grasp demo with AI hook.")
    parser.add_argument("--shape", choices=get_available_shapes(), default="cylinder")
    parser.add_argument("--variant", choices=["small", "medium", "large"], default="medium")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--loop", action="store_true",
                        help="Keep running new grasps until the viewer closes.")
    parser.add_argument("--trials", type=int, default=1,
                        help="Number of visual trials when --loop is not set.")
    parser.add_argument("--save", action="store_true",
                        help="Save each demo grasp JSON to demo_grasps/.")
    parser.add_argument("--output-dir", default="demo_grasps")
    parser.add_argument("--static", action="store_true",
                        help="Keep the object fixed in space instead of using the default dynamic object.")
    parser.add_argument("--ai-module", default=None,
                        help="Python file or import path containing a Recognizer class.")
    parser.add_argument("--ai-class", default="Recognizer")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--no-viewer", action="store_true",
                        help="Run the same demo logic without opening a MuJoCo window.")
    parser.add_argument("--open-steps", type=int, default=120)
    parser.add_argument("--close-steps", type=int, default=900)
    parser.add_argument("--hold-steps", type=int, default=240)
    parser.add_argument("--sample-every", type=int, default=12)
    parser.add_argument("--joint-noise-std", type=float, default=0.001)
    parser.add_argument("--tactile", choices=("none", "taxel"), default="none",
                        help="Optional fingertip tactile array for the AI observation.")
    parser.add_argument("--taxel-rows", type=int, default=8)
    parser.add_argument("--taxel-cols", type=int, default=8)
    parser.add_argument("--taxel-noise-std", type=float, default=0.0)
    parser.add_argument("--position-jitter", type=float, default=0.0,
                        help="Uniform object position jitter in meters. Defaults to 0 so the object stays in the palm.")
    parser.add_argument("--angle-jitter", type=float, default=math.pi)
    return parser.parse_args()


def choose_variant(shape, label):
    variants = default_variants([shape])
    for variant in variants:
        if variant["label"] == label:
            return variant
    if not variants:
        return {"shape": shape, "label": label, "params": {}}
    return variants[0]


def _sync_viewer(viewer):
    if viewer is not None:
        viewer.sync()


def _step(model, data, viewer, realtime):
    started = time.time()
    mujoco.mj_step(model, data)
    _sync_viewer(viewer)
    if realtime and viewer is not None:
        delay = model.opt.timestep - (time.time() - started)
        if delay > 0:
            time.sleep(delay)


def run_visual_trial(model, data, viewer, rng, args, recognizer, trial_index):
    mujoco.mj_resetData(model, data)

    open_targets = np.zeros(model.nu)
    _set_finger_targets(open_targets, FINGER_OPEN_TARGETS)
    data.ctrl[:model.nu] = open_targets

    pos, euler = _random_trial_pose(rng, args.position_jitter, args.angle_jitter)
    _set_object_pose(model, data, pos, euler)

    time_series = []
    step = 0
    phases = [
        ("open", args.open_steps, open_targets, 1.0),
        ("close", args.close_steps, _randomized_close_targets(model, rng), float(rng.uniform(0.012, 0.040))),
        ("hold", args.hold_steps, None, 0.025),
    ]

    close_targets = phases[1][2].copy()
    print(f"[demo] Trial {trial_index}: open hand, place object, close fingers.")

    for phase, count, targets, speed in phases:
        for _ in range(count):
            if viewer is not None and not viewer.is_running():
                return False

            if phase == "open":
                data.ctrl[:model.nu] = targets
            elif phase == "close":
                data.ctrl[:model.nu] += speed * (targets - data.ctrl[:model.nu])
            else:
                data.ctrl[:model.nu] += speed * (close_targets - data.ctrl[:model.nu])

            _step(model, data, viewer, realtime=True)
            if step % args.sample_every == 0:
                time_series.append(_observe(model, data, rng, args, step, phase))
            step += 1

    final_tactile = _tactile_reading(model, data, args, rng)
    observation = build_ai_observation(
        model, data, time_series=time_series, tactile=final_tactile
    )
    prediction = recognizer.predict(observation)
    contacts = _contact_summary(model, data)

    print(
        "[demo] AI prediction: "
        f"{prediction.get('label', 'unknown')} "
        f"confidence={prediction.get('confidence', 0.0):.3f} "
        f"contacts={contacts['object_hand_contacts']} "
        f"force={contacts['object_normal_force']:.3f}"
    )

    if args.save:
        metadata = {
            "collector": "visual_demo.py",
            "batch_time": datetime.now().isoformat(),
            "trial_index": trial_index,
            "ai_prediction": prediction,
            "trial": {
                "success": bool(
                    contacts["object_hand_contacts"] >= 2
                    and contacts["object_normal_force"] > 0.02
                ),
            },
        }
        save_grasp_data(
            model=model,
            data=data,
            shape_name=args.shape,
            shape_params=args.object_params,
            output_dir=args.output_dir,
            filename_prefix=f"demo_{args.shape}_{args.variant}_trial{trial_index:04d}",
            extra_metadata=metadata,
            time_series=time_series,
            tactile=final_tactile,
        )

    return True


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    variant = choose_variant(args.shape, args.variant)
    object_params = _randomized_physics_params(
        variant["params"], rng, fixed_object=args.static
    )
    object_params["pos"] = tuple(DEFAULT_POS)
    object_params["euler"] = tuple(DEFAULT_EULER)
    args.object_params = dict(object_params)

    scene_path = build_scene(shape=args.shape, **object_params)
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)
    recognizer = load_recognizer(
        module_path=args.ai_module,
        class_name=args.ai_class,
        model_path=args.model_path,
    )

    object_mode = "static" if args.static else "dynamic"
    print(f"[demo] Shape: {args.shape}:{args.variant}")
    print(f"[demo] Object mode: {object_mode}")
    print(f"[demo] Palm object position: {PALM_OBJECT_POS.tolist()}")
    print(f"[demo] Position jitter: {args.position_jitter}")
    print("[demo] Close the MuJoCo viewer window to stop.")

    viewer = None
    try:
        if not args.no_viewer:
            from mujoco import viewer as mujoco_viewer
            viewer = mujoco_viewer.launch_passive(model, data)

        trial_index = 0
        while args.loop or trial_index < args.trials:
            if viewer is not None and not viewer.is_running():
                break
            keep_running = run_visual_trial(
                model, data, viewer, rng, args, recognizer, trial_index
            )
            if not keep_running:
                break
            trial_index += 1
            if args.loop:
                time.sleep(0.6)
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()

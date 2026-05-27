"""
main.py
-------
Interactive Allegro Hand Grasping Simulator using MuJoCo.

Usage:
    python main.py --shape cylinder
    python main.py --shape box --size 0.04 0.04 0.04
    python main.py --shape sphere --radius 0.035
    python main.py --shape capsule --radius 0.02 --length 0.08
    python main.py --shape pipe --radius 0.018 --length 0.12

A tkinter control panel with buttons opens alongside the MuJoCo viewer.
Keyboard shortcuts still work in the viewer window.
"""

import argparse
import os
import sys
import time
import threading
from datetime import datetime

# ------------------------------------------------------------------ #
#  Pre-flight checks                                                  #
# ------------------------------------------------------------------ #

def check_dependencies():
    """Make sure MuJoCo and NumPy are available."""
    try:
        import mujoco           # noqa: F401
    except ImportError:
        print("ERROR: MuJoCo Python bindings not found.")
        print("Install with:  pip install mujoco")
        sys.exit(1)
    try:
        import numpy            # noqa: F401
    except ImportError:
        print("ERROR: NumPy not found.")
        print("Install with:  pip install numpy")
        sys.exit(1)

check_dependencies()

import mujoco
import mujoco.viewer
import numpy as np

# Local modules
from object_generator import get_available_shapes
from scene_builder import build_scene, GENERATED_SCENE_PATH
from controls import HandController, print_controls_help
from data_logger import save_grasp_data
from gui import SimulatorGUI
from tactile_sensors import read_taxel_array, save_tactile_finger_images

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_UI_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "main_ui_collected_grasps")

# ------------------------------------------------------------------ #
#  Argument parsing                                                   #
# ------------------------------------------------------------------ #

def parse_args():
    """Parse command-line arguments for shape selection and parameters."""
    parser = argparse.ArgumentParser(
        description="Allegro Hand Grasping Simulator",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    shapes = get_available_shapes()
    parser.add_argument("--shape", type=str, default="cylinder",
                        choices=shapes,
                        help=f"Primitive shape.\nChoices: {', '.join(shapes)}")
    parser.add_argument("--size",     type=float, nargs="+", default=None)
    parser.add_argument("--radius",   type=float, default=None)
    parser.add_argument("--length",   type=float, default=None)
    parser.add_argument("--mass",     type=float, default=None)
    parser.add_argument("--pos",      type=float, nargs=3, default=None)
    parser.add_argument("--euler",    type=float, nargs=3, default=None)
    parser.add_argument("--friction", type=float, nargs=3, default=None)
    parser.add_argument("--color",    type=float, nargs=4, default=None)
    parser.add_argument("--spawn",    type=str, default="hand",
                        choices=["hand", "table"],
                        help="Where to spawn the object: 'hand' or 'table'.")
    parser.add_argument("--output-dir", default=MAIN_UI_OUTPUT_DIR,
                        help="Base directory for main UI grasp saves.")
    parser.add_argument("--tactile", choices=("none", "taxel"), default="none",
                        help="Enable optional tactile taxel logging for saves.")
    parser.add_argument("--taxel-rows", type=int, default=8,
                        help="Rows per fingertip tactile array.")
    parser.add_argument("--taxel-cols", type=int, default=8,
                        help="Columns per fingertip tactile array.")
    parser.add_argument("--taxel-noise-std", type=float, default=0.0,
                        help="Gaussian noise added to simulated tactile taxel values.")
    parser.add_argument("--no-gui",   action="store_true",
                        help="Run without the tkinter control panel.")
    return parser.parse_args()


def build_object_kwargs(args):
    """Convert parsed CLI args into kwargs for the object generator."""
    kwargs = {}
    if args.pos:      kwargs["pos"]      = tuple(args.pos)
    if args.euler:    kwargs["euler"]    = tuple(args.euler)
    if args.mass:     kwargs["mass"]     = args.mass
    if args.friction: kwargs["friction"] = tuple(args.friction)
    if args.color:    kwargs["rgba"]     = tuple(args.color)

    shape = args.shape.lower()
    if shape in ("box", "block"):
        if args.size: kwargs["size"] = tuple(args.size)
    elif shape == "cube":
        if args.size:     kwargs["size"] = args.size[0]
        elif args.radius: kwargs["size"] = args.radius
    elif shape == "sphere":
        if args.radius: kwargs["radius"] = args.radius
    elif shape in ("cylinder", "capsule", "pipe"):
        if args.radius: kwargs["radius"] = args.radius
        if args.length: kwargs["length"] = args.length
    elif shape == "disk":
        if args.radius: kwargs["radius"] = args.radius
        if args.length: kwargs["thickness"] = args.length
    elif shape == "ellipsoid":
        if args.size: kwargs["size"] = tuple(args.size)
    return kwargs


# ------------------------------------------------------------------ #
#  Global state for viewer key callback                               #
# ------------------------------------------------------------------ #

_state = {
    "controller": None, "model": None, "data": None,
    "shape_name": "", "shape_params": {},
    "save_callback": None,
}


def _safe_path_part(value):
    text = str(value).strip().lower()
    safe = []
    for char in text:
        if char.isalnum() or char in ("-", "_"):
            safe.append(char)
        else:
            safe.append("_")
    return "".join(safe).strip("_") or "item"


def _new_run_dir(output_dir):
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir = os.path.abspath(os.path.join(output_dir, run_id))
    os.makedirs(run_dir, exist_ok=True)
    return run_id, run_dir


def _read_tactile_if_enabled(model, data, tactile_settings, rng):
    if tactile_settings.get("mode") != "taxel":
        return None
    return read_taxel_array(
        model=model,
        data=data,
        rows=int(tactile_settings.get("rows", 8)),
        cols=int(tactile_settings.get("cols", 8)),
        noise_std=float(tactile_settings.get("noise_std", 0.0)),
        rng=rng,
    )


def _save_main_ui_grasp(
    model, data, shape_name, shape_params,
    run_id, run_dir, save_counter, tactile_settings, rng,
):
    save_counter["count"] += 1
    save_index = save_counter["count"]
    prefix = f"{_safe_path_part(shape_name)}_manual{save_index:04d}"
    grasp_dir = os.path.abspath(
        os.path.join(run_dir, f"{save_index:04d}_{_safe_path_part(shape_name)}_manual")
    )
    os.makedirs(grasp_dir, exist_ok=True)

    tactile = _read_tactile_if_enabled(model, data, tactile_settings, rng)
    tactile_image_paths = {}
    if tactile is not None:
        image_dir = os.path.join(grasp_dir, "tactile_images")
        image_prefix = f"{prefix}_tactile_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        tactile_image_paths = save_tactile_finger_images(
            tactile, image_dir, image_prefix, cell_size=24
        )

    metadata = {
        "collector": "main.py",
        "batch_time": datetime.now().isoformat(),
        "run_id": run_id,
        "run_dir": run_dir,
        "grasp_dir": grasp_dir,
        "tactile": {
            "mode": tactile_settings.get("mode", "none"),
            "taxel_rows": int(tactile_settings.get("rows", 8)),
            "taxel_cols": int(tactile_settings.get("cols", 8)),
            "taxel_noise_std": float(tactile_settings.get("noise_std", 0.0)),
            "image_paths": tactile_image_paths,
            "image_saved": bool(tactile_image_paths),
        },
    }

    return save_grasp_data(
        model=model,
        data=data,
        shape_name=shape_name,
        shape_params=shape_params,
        output_dir=grasp_dir,
        filename_prefix=prefix,
        extra_metadata=metadata,
        tactile=tactile,
    )


def key_callback(keycode):
    """Handle keyboard input from the MuJoCo viewer."""
    ctrl = _state["controller"]
    data = _state["data"]
    model = _state["model"]
    if ctrl is None or data is None:
        return

    if   keycode == ord('C'): ctrl.close_all_fingers()
    elif keycode == ord('O'): ctrl.open_all_fingers()
    elif keycode == ord('1'): ctrl.close_finger(1)
    elif keycode == ord('2'): ctrl.close_finger(2)
    elif keycode == ord('3'): ctrl.close_finger(3)
    elif keycode == ord('4'): ctrl.close_finger(4)
    elif keycode == ord('5'): ctrl.open_finger(1)
    elif keycode == ord('6'): ctrl.open_finger(2)
    elif keycode == ord('7'): ctrl.open_finger(3)
    elif keycode == ord('8'): ctrl.open_finger(4)
    elif keycode == ord('Q'): ctrl.decrease_speed()
    elif keycode == ord('E'): ctrl.increase_speed()
    elif keycode == ord('W'): ctrl.move_object(data, 1, +1)
    elif keycode == ord('S'): ctrl.move_object(data, 1, -1)
    elif keycode == ord('A'): ctrl.move_object(data, 0, -1)
    elif keycode == ord('D'): ctrl.move_object(data, 0, +1)
    elif keycode == ord('Z'): ctrl.move_object(data, 2, -1)
    elif keycode == ord('X'): ctrl.move_object(data, 2, +1)
    elif keycode == ord('I'): ctrl.rotate_object(data, 1, +1)
    elif keycode == ord('K'): ctrl.rotate_object(data, 1, -1)
    elif keycode == ord('J'): ctrl.rotate_object(data, 2, +1)
    elif keycode == ord('L'): ctrl.rotate_object(data, 2, -1)
    elif keycode == ord('U'): ctrl.rotate_object(data, 0, +1)
    elif keycode == ord('T'): ctrl.reset_object_pose(data)
    elif keycode == ord('P'):
        save_cb = _state.get("save_callback")
        if save_cb is not None:
            save_cb()
        else:
            save_grasp_data(model, data, _state["shape_name"], _state["shape_params"])
    elif keycode == ord('R'):
        ctrl.save_to_memory(data)
        ctrl.reset_from_memory(data)


# ------------------------------------------------------------------ #
#  Simulation thread (runs physics while tkinter owns main thread)    #
# ------------------------------------------------------------------ #

def simulation_loop(model, data, controller, viewer):
    """Step the physics in a background thread."""
    while viewer.is_running():
        step_start = time.time()
        if not controller.paused:
            with controller.lock:
                controller.update_actuators(data)
                mujoco.mj_step(model, data)
        viewer.sync()
        elapsed = time.time() - step_start
        dt = model.opt.timestep - elapsed
        if dt > 0:
            time.sleep(dt)


# ------------------------------------------------------------------ #
#  Run with GUI (default)                                             #
# ------------------------------------------------------------------ #

def run_with_gui(model, data, controller, shape_name, shape_params, args):
    """Launch MuJoCo viewer + tkinter control panel."""
    run_id, run_dir = _new_run_dir(args.output_dir)
    save_counter = {"count": 0}
    tactile_settings = {
        "mode": args.tactile,
        "rows": args.taxel_rows,
        "cols": args.taxel_cols,
        "noise_std": args.taxel_noise_std,
    }
    tactile_rng = np.random.default_rng()
    print(f"[main] Save run folder: {run_dir}")

    viewer = mujoco.viewer.launch_passive(model, data,
                                           key_callback=key_callback)

    # Save / reset callbacks for the GUI buttons
    def do_save():
        with controller.lock:
            _save_main_ui_grasp(
                model=model,
                data=data,
                shape_name=shape_name,
                shape_params=shape_params,
                run_id=run_id,
                run_dir=run_dir,
                save_counter=save_counter,
                tactile_settings=tactile_settings,
                rng=tactile_rng,
            )
    _state["save_callback"] = do_save

    def do_reset():
        controller.save_to_memory(data)
        controller.reset_from_memory(data)

    def do_change_fixed(is_fixed):
        shape_params["is_fixed"] = is_fixed
        do_change_shape(shape_name, force=True)

    def do_change_shape(new_shape, force=False):
        nonlocal model, data, controller, viewer, sim_thread, shape_name
        if new_shape == shape_name and not force:
            return
            
        print(f"\n[main] Changing shape to {new_shape}...")
        
        # Stop current viewer (which breaks the sim_thread loop)
        try:
            viewer.close()
        except Exception:
            pass
        
        # Generate new scene
        try:
            scene_path = build_scene(shape=new_shape, **shape_params)
            new_model = mujoco.MjModel.from_xml_path(scene_path)
            new_data = mujoco.MjData(new_model)
            new_controller = HandController(new_model)
            
            # Inherit overrides
            new_controller.default_object_pos = controller.default_object_pos.copy()
            new_controller.default_object_euler = controller.default_object_euler.copy()
            new_controller.set_spawn_mode(controller.spawn_mode, new_data)
            # Retain pause state if desired, but probably safer to start running or paused
            new_controller.paused = controller.paused
            
            # Update state
            shape_name = new_shape
            model = new_model
            data = new_data
            controller = new_controller
            
            _state.update({
                "controller": controller, "model": model, "data": data,
                "shape_name": shape_name,
            })
            
            # Launch new viewer and thread
            viewer = mujoco.viewer.launch_passive(model, data, key_callback=key_callback)
            sim_thread = threading.Thread(
                target=simulation_loop,
                args=(model, data, controller, viewer),
                daemon=True,
            )
            sim_thread.start()
            
            # Tell the GUI about the new objects
            gui.update_sim(model, data, controller, viewer, shape_name)
            
        except Exception as e:
            print(f"[main] Error changing shape: {e}")

    # Start the physics in a background thread
    sim_thread = threading.Thread(
        target=simulation_loop,
        args=(model, data, controller, viewer),
        daemon=True,
    )
    sim_thread.start()

    # Build and run the tkinter control panel (blocks on main thread)
    gui = SimulatorGUI(
        model=model, data=data, controller=controller,
        viewer=viewer, shape_name=shape_name,
        shape_params=shape_params,
        save_callback=do_save, reset_callback=do_reset,
        change_shape_cb=do_change_shape,
        change_fixed_cb=do_change_fixed,
        tactile_settings=tactile_settings
    )
    gui.run()

    # When tkinter quits, close the viewer
    try:
        viewer.close()
    except Exception:
        pass

    print("\n[main] Simulator closed.")


# ------------------------------------------------------------------ #
#  Run without GUI (headless keyboard-only mode)                      #
# ------------------------------------------------------------------ #

def run_headless(model, data, controller, shape_name, shape_params, args):
    """Original keyboard-only mode with terminal status output."""
    run_id, run_dir = _new_run_dir(args.output_dir)
    save_counter = {"count": 0}
    tactile_settings = {
        "mode": args.tactile,
        "rows": args.taxel_rows,
        "cols": args.taxel_cols,
        "noise_std": args.taxel_noise_std,
    }
    tactile_rng = np.random.default_rng()
    print(f"[main] Save run folder: {run_dir}")

    def do_save():
        with controller.lock:
            _save_main_ui_grasp(
                model=model,
                data=data,
                shape_name=shape_name,
                shape_params=shape_params,
                run_id=run_id,
                run_dir=run_dir,
                save_counter=save_counter,
                tactile_settings=tactile_settings,
                rng=tactile_rng,
            )

    _state["save_callback"] = do_save
    print_controls_help()

    last_print = 0
    with mujoco.viewer.launch_passive(model, data,
                                       key_callback=key_callback) as viewer:
        while viewer.is_running():
            t0 = time.time()
            controller.update_actuators(data)
            mujoco.mj_step(model, data)

            now = time.time()
            if now - last_print > 1.0:
                status = controller.get_status_string(model, data, shape_name)
                print(f"\r{'─'*50}")
                for line in status.split("\n"):
                    print(f"  {line}")
                last_print = now

            viewer.sync()
            dt = model.opt.timestep - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)

    print("\n[main] Simulator closed.")


# ------------------------------------------------------------------ #
#  Entry point                                                        #
# ------------------------------------------------------------------ #

def main():
    args = parse_args()
    shape_name = args.shape.lower()
    object_kwargs = build_object_kwargs(args)

    print(f"\n{'='*60}")
    print(f"  Allegro Hand Grasping Simulator")
    print(f"  Shape: {shape_name}")
    if object_kwargs:
        print(f"  Params: {object_kwargs}")
    print(f"{'='*60}\n")

    # Build the scene
    try:
        scene_path = build_scene(shape=shape_name, **object_kwargs)
    except (FileNotFoundError, ValueError) as e:
        print(f"\nERROR: {e}")
        sys.exit(1)

    # Load the model
    try:
        model = mujoco.MjModel.from_xml_path(scene_path)
    except Exception as e:
        print(f"\nERROR: Failed to load MuJoCo model:\n  {e}")
        sys.exit(1)

    data = mujoco.MjData(model)
    controller = HandController(model)

    # Apply CLI overrides
    if args.pos:   controller.default_object_pos   = np.array(args.pos)
    if args.euler: controller.default_object_euler  = np.array(args.euler)

    # Set initial spawn mode
    controller.set_spawn_mode(args.spawn, data)

    _state.update({
        "controller": controller, "model": model, "data": data,
        "shape_name": shape_name, "shape_params": object_kwargs,
    })

    # Launch
    if args.no_gui:
        run_headless(model, data, controller, shape_name, object_kwargs, args)
    else:
        run_with_gui(model, data, controller, shape_name, object_kwargs, args)

    # Cleanup
    if os.path.isfile(GENERATED_SCENE_PATH):
        try:
            os.remove(GENERATED_SCENE_PATH)
        except OSError:
            pass


if __name__ == "__main__":
    main()

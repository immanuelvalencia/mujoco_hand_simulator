"""
ai_recognizer.py
----------------
Small adapter layer for the shape-recognition model.

Next time, replace DummyShapeRecognizer or pass a custom recognizer module to
visual_demo.py. A recognizer only needs a predict(observation) method.
"""

import importlib
import importlib.util
import os


class ShapeRecognizer:
    """Interface expected by the visual demo."""

    def predict(self, observation):
        raise NotImplementedError


class DummyShapeRecognizer(ShapeRecognizer):
    """Placeholder recognizer until a trained model is available."""

    def __init__(self, model_path=None):
        self.model_path = model_path

    def predict(self, observation):
        return {
            "label": "untrained",
            "confidence": 0.0,
            "scores": {},
            "note": "Connect a trained recognizer with --ai-module later.",
        }


def build_ai_observation(model, data, time_series=None, tactile=None):
    """Build the model input payload from joint angles and optional tactile data."""
    joint_names = []
    angles = []
    for act_id in range(model.nu):
        jnt_id = model.actuator_trnid[act_id, 0]
        qpos_adr = model.jnt_qposadr[jnt_id]
        joint_names.append(model.joint(jnt_id).name)
        angles.append(float(data.qpos[qpos_adr]))

    observation = {
        "schema_version": "joint_angles_tactile_v1" if tactile else "joint_angles_only_v1",
        "joint_names": joint_names,
        "joint_angles_rad": angles,
        "time_series": time_series or [],
    }
    if tactile is not None:
        observation["tactile"] = tactile
    return observation


def _load_module_from_file(path):
    module_name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load recognizer module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_recognizer(module_path=None, class_name="Recognizer", model_path=None):
    """Load a recognizer class or return the dummy recognizer.

    Custom module contract:
        class Recognizer:
            def __init__(self, model_path=None): ...
            def predict(self, observation: dict) -> dict: ...
    """
    if module_path is None:
        return DummyShapeRecognizer(model_path=model_path)

    if module_path.endswith(".py") or os.path.sep in module_path:
        module = _load_module_from_file(os.path.abspath(module_path))
    else:
        module = importlib.import_module(module_path)

    recognizer_cls = getattr(module, class_name)
    try:
        return recognizer_cls(model_path=model_path)
    except TypeError:
        return recognizer_cls()

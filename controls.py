"""
controls.py
-----------
Keyboard and mouse control handler for the Allegro Hand simulator.

Keyboard mapping (hand control):
    C           - Close all fingers (grasp)
    O           - Open all fingers
    1 / 2 / 3 / 4  - Close finger 1 (index) / 2 (middle) / 3 (ring) / 4 (thumb)
    Shift+1..4  - Open that specific finger
    Q / E       - Decrease / increase closing speed
    R           - Reset simulation
    P           - Save current grasp pose to JSON
    ESC         - Exit the simulator

Keyboard mapping (object control):
    W / S       - Move object forward / backward (+Y / -Y)
    A / D       - Move object left / right (-X / +X)
    Z / X       - Move object down / up (-Z / +Z)
    I / K       - Rotate object pitch
    J / L       - Rotate object yaw
    U / O_key   - Rotate object roll  (we use 'O' carefully to avoid grasp conflict)
    T           - Reset object to default pose

Mouse control (object):
    Left-drag   - Move selected object in XY plane
    Scroll      - Move object along Z axis
"""

import threading
import numpy as np


# ------------------------------------------------------------------ #
#  Finger configuration for the Allegro Hand                          #
# ------------------------------------------------------------------ #

# Actuator indices for each finger (0-based)
# Index (ff): actuators 0-3,  Middle (mf): 4-7,
# Ring (rf): 8-11,  Thumb (th): 12-15
FINGER_ACTUATORS = {
    1: [0, 1, 2, 3],     # First finger (index)
    2: [4, 5, 6, 7],     # Middle finger
    3: [8, 9, 10, 11],   # Ring finger
    4: [12, 13, 14, 15], # Thumb
}

# Joint close targets (in radians) — roughly a power grasp
FINGER_CLOSE_TARGETS = {
    1: [0.0,  1.4,  1.4,  1.2],   # Index
    2: [0.0,  1.4,  1.4,  1.2],   # Middle
    3: [0.0,  1.4,  1.4,  1.2],   # Ring
    4: [1.2,  0.9,  1.2,  1.4],   # Thumb
}

# Joint open targets (in radians) — fully open
FINGER_OPEN_TARGETS = {
    1: [0.0, 0.0, 0.0, 0.0],
    2: [0.0, 0.0, 0.0, 0.0],
    3: [0.0, 0.0, 0.0, 0.0],
    4: [0.4, 0.0, 0.0, 0.0],  # Thumb base has offset
}


class HandController:
    """Manages the state of the robotic hand controls.
    
    Attributes:
        closing_speed: How fast the fingers move toward targets (0..1 blend).
        move_step: Translation step size for object movement.
        rot_step: Rotation step size for object rotation (radians).
        finger_states: Dict mapping finger number → 'open' or 'close'.
        ctrl_targets: Current control targets for all 16 actuators.
    """

    def __init__(self, model):
        """Initialize the controller with the MuJoCo model.
        
        Args:
            model: MuJoCo MjModel instance.
        """
        self.model = model
        self.num_actuators = model.nu  # Should be 16 for Allegro

        # Speed settings
        self.closing_speed = 0.02    # Blending factor per step
        self.min_speed = 0.005
        self.max_speed = 0.15
        self.speed_step = 0.005

        # Object movement settings
        self.move_step = 0.002       # Translation per key press (meters)
        self.rot_step = 0.05         # Rotation per key press (radians)

        # Current control targets (start at zero = open)
        self.ctrl_targets = np.zeros(self.num_actuators)

        # Thread lock: protects model/data from concurrent access
        # between the simulation thread (mj_step) and GUI thread.
        self.lock = threading.Lock()

        # Pause state
        self.paused = False

        # Per-finger state tracking
        self.finger_states = {1: "open", 2: "open", 3: "open", 4: "open"}

        # Spawn mode: "hand" = object between fingers, "table" = on table
        self.spawn_mode = "hand"

        # Default poses per spawn mode
        self.SPAWN_PRESETS = {
            "hand":  {"pos": np.array([0.045, 0.0, 0.045]),
                      "euler": np.array([-1.5708, 0.0, 0.0])},
            "table": {"pos": np.array([0.06, 0.0, -0.015]),
                      "euler": np.array([0.0, 0.0, 0.0])},
        }
        self.default_object_pos = self.SPAWN_PRESETS["hand"]["pos"].copy()
        self.default_object_euler = self.SPAWN_PRESETS["hand"]["euler"].copy()

        # Hand movement settings
        self.hand_move_step = 0.003  # meters per button press
        self.hand_rot_step = 0.05    # radians per button press

        # Store default hand pose for reset
        import mujoco
        palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "palm")
        if palm_id >= 0:
            self.default_hand_pos = model.body_pos[palm_id].copy()
            self.default_hand_quat = model.body_quat[palm_id].copy()
        else:
            self.default_hand_pos = np.zeros(3)
            self.default_hand_quat = np.array([1.0, 0.0, 0.0, 0.0])

        # Object scale: multiplier applied to base geom sizes
        self.object_scale = np.array([1.0, 1.0, 1.0])
        self.base_geom_sizes = {}
        obj_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
        if obj_body_id >= 0:
            geom_adr = model.body_geomadr[obj_body_id]
            geom_num = model.body_geomnum[obj_body_id]
            for i in range(geom_num):
                geom_id = geom_adr + i
                self.base_geom_sizes[geom_id] = model.geom_size[geom_id].copy()

        # Memory: stores user-adjusted values that persist across resets
        self.memory = {
            "hand_pos": self.default_hand_pos.copy(),
            "hand_quat": self.default_hand_quat.copy(),
            "object_pos": self.default_object_pos.copy(),
            "object_euler": self.default_object_euler.copy(),
            "object_scale": np.array([1.0, 1.0, 1.0]),
            "closing_speed": self.closing_speed,
            "spawn_mode": self.spawn_mode,
        }

        # Mouse drag state
        self.mouse_dragging = False
        self.last_mouse_x = 0
        self.last_mouse_y = 0

    # -------------------------------------------------------------- #
    #  Memory: persist settings across resets                          #
    # -------------------------------------------------------------- #

    def save_to_memory(self, data):
        """Snapshot current positions, scale, speed into memory."""
        import mujoco
        palm_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "palm")
        if palm_id >= 0:
            self.memory["hand_pos"] = self.model.body_pos[palm_id].copy()
            self.memory["hand_quat"] = self.model.body_quat[palm_id].copy()

        obj_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "object")
        if obj_body_id >= 0:
            jnt_adr = self.model.body_jntadr[obj_body_id]
            if jnt_adr >= 0:
                qpos_adr = self.model.jnt_qposadr[jnt_adr]
                self.memory["object_pos"] = data.qpos[qpos_adr:qpos_adr+3].copy()
            else:
                self.memory["object_pos"] = self.model.body_pos[obj_body_id].copy()

        self.memory["object_scale"] = self.object_scale.copy()
        self.memory["closing_speed"] = self.closing_speed
        self.memory["spawn_mode"] = self.spawn_mode

    def reset_from_memory(self, data):
        """Reset simulation but restore positions/scale from memory."""
        import mujoco

        with self.lock:
            # Reset physics
            mujoco.mj_resetData(self.model, data)

            # Restore hand position
            palm_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "palm")
            if palm_id >= 0:
                self.model.body_pos[palm_id] = self.memory["hand_pos"].copy()
                self.model.body_quat[palm_id] = self.memory["hand_quat"].copy()

            # Restore object position
            obj_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "object")
            if obj_body_id >= 0:
                jnt_adr = self.model.body_jntadr[obj_body_id]
                if jnt_adr >= 0:
                    qpos_adr = self.model.jnt_qposadr[jnt_adr]
                    data.qpos[qpos_adr:qpos_adr+3] = self.memory["object_pos"].copy()
                    quat = _euler_to_quat(self.default_object_euler)
                    data.qpos[qpos_adr+3:qpos_adr+7] = quat
                else:
                    self.model.body_pos[obj_body_id] = self.memory["object_pos"].copy()
                    self.model.body_quat[obj_body_id] = _euler_to_quat(self.default_object_euler)

            # Restore scale
            for geom_id, base_size in self.base_geom_sizes.items():
                self.model.geom_size[geom_id][:3] = base_size[:3] * self.memory["object_scale"]
            self.object_scale = self.memory["object_scale"].copy()

            # Restore speed
            self.closing_speed = self.memory["closing_speed"]

            # Reset actuator targets
            self.ctrl_targets[:] = 0.0
            self.finger_states = {1: "open", 2: "open", 3: "open", 4: "open"}

            mujoco.mj_forward(self.model, data)

        print("[controls] Simulation reset (memory preserved)")

    # -------------------------------------------------------------- #
    #  Spawn mode                                                      #
    # -------------------------------------------------------------- #

    def set_spawn_mode(self, mode, data):
        """Switch between 'hand' and 'table' spawn modes.

        Args:
            mode: 'hand' or 'table'.
            data: MuJoCo MjData.
        """
        if mode not in self.SPAWN_PRESETS:
            return
        self.spawn_mode = mode
        preset = self.SPAWN_PRESETS[mode]
        self.default_object_pos = preset["pos"].copy()
        self.default_object_euler = preset["euler"].copy()
        self.memory["spawn_mode"] = mode
        self.memory["object_pos"] = preset["pos"].copy()
        self.memory["object_euler"] = preset["euler"].copy()
        # Move the object to the new spawn position
        self.reset_object_pose(data)
        print(f"[controls] Spawn mode: {mode}")

    # -------------------------------------------------------------- #
    #  Object scale                                                    #
    # -------------------------------------------------------------- #

    def set_object_scale_axis(self, data, axis, scale):
        """Change the object size by a scale factor along an axis.

        Args:
            data: MuJoCo MjData.
            axis: 0=X, 1=Y, 2=Z
            scale: Multiplier (e.g. 1.0 = original, 2.0 = double).
        """
        import mujoco
        self.object_scale[axis] = scale
        self.memory["object_scale"] = self.object_scale.copy()
        with self.lock:
            for geom_id, base_size in self.base_geom_sizes.items():
                self.model.geom_size[geom_id][:3] = base_size[:3] * self.object_scale

    # -------------------------------------------------------------- #
    #  Hand control methods                                           #
    # -------------------------------------------------------------- #
    
    def set_joint_target(self, act_id, target_val):
        """Set the target angle for a single actuator."""
        if 0 <= act_id < self.num_actuators:
            self.ctrl_targets[act_id] = target_val

    def close_all_fingers(self):
        """Set all fingers to close."""
        for finger in [1, 2, 3, 4]:
            self.close_finger(finger)
        print("[controls] Closing all fingers")

    def open_all_fingers(self):
        """Set all fingers to open."""
        for finger in [1, 2, 3, 4]:
            self.open_finger(finger)
        print("[controls] Opening all fingers")

    def close_finger(self, finger_num):
        """Set a specific finger to close.
        
        Args:
            finger_num: Finger number (1=index, 2=middle, 3=ring, 4=thumb).
        """
        if finger_num not in FINGER_ACTUATORS:
            return
        self.finger_states[finger_num] = "close"
        actuator_ids = FINGER_ACTUATORS[finger_num]
        targets = FINGER_CLOSE_TARGETS[finger_num]
        for act_id, target in zip(actuator_ids, targets):
            self.ctrl_targets[act_id] = target

    def open_finger(self, finger_num):
        """Set a specific finger to open.
        
        Args:
            finger_num: Finger number (1=index, 2=middle, 3=ring, 4=thumb).
        """
        if finger_num not in FINGER_ACTUATORS:
            return
        self.finger_states[finger_num] = "open"
        actuator_ids = FINGER_ACTUATORS[finger_num]
        targets = FINGER_OPEN_TARGETS[finger_num]
        for act_id, target in zip(actuator_ids, targets):
            self.ctrl_targets[act_id] = target

    def increase_speed(self):
        """Increase the closing speed."""
        self.closing_speed = min(self.closing_speed + self.speed_step, self.max_speed)
        print(f"[controls] Speed: {self.closing_speed:.3f}")

    def decrease_speed(self):
        """Decrease the closing speed."""
        self.closing_speed = max(self.closing_speed - self.speed_step, self.min_speed)
        print(f"[controls] Speed: {self.closing_speed:.3f}")

    def update_actuators(self, data):
        """Smoothly blend the actual control values toward the targets.
        
        Call this every simulation step.
        
        Args:
            data: MuJoCo MjData instance.
        """
        for i in range(self.num_actuators):
            current = data.ctrl[i]
            target = self.ctrl_targets[i]
            # Exponential smoothing
            data.ctrl[i] = current + self.closing_speed * (target - current)

    # -------------------------------------------------------------- #
    #  Hand position / rotation methods                               #
    # -------------------------------------------------------------- #

    def move_hand(self, data, axis, direction):
        """Move the entire hand along a world axis.

        Modifies model.body_pos for the palm body. The next mj_step
        in the simulation loop handles forward kinematics.

        Args:
            data: MuJoCo MjData instance.
            axis: 0=X, 1=Y, 2=Z.
            direction: +1 or -1.
        """
        import mujoco
        try:
            palm_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "palm")
            if palm_id >= 0:
                with self.lock:
                    self.model.body_pos[palm_id][axis] += direction * self.hand_move_step
        except Exception as e:
            print(f"[controls] Error moving hand: {e}")

    def rotate_hand(self, data, axis, direction):
        """Rotate the entire hand around a world axis.

        Args:
            data: MuJoCo MjData instance.
            axis: 0=X (roll), 1=Y (pitch), 2=Z (yaw).
            direction: +1 or -1.
        """
        import mujoco
        try:
            palm_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "palm")
            if palm_id < 0:
                return
            quat = self.model.body_quat[palm_id].copy()
            angle = direction * self.hand_rot_step
            half = angle / 2.0
            dq = np.array([np.cos(half), 0.0, 0.0, 0.0])
            dq[1 + axis] = np.sin(half)
            new_quat = _quat_multiply(dq, quat)
            new_quat /= np.linalg.norm(new_quat)
            with self.lock:
                self.model.body_quat[palm_id] = new_quat
        except Exception as e:
            print(f"[controls] Error rotating hand: {e}")

    def reset_hand_pose(self, data):
        """Reset the hand to its default position and orientation."""
        import mujoco
        try:
            palm_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "palm")
            if palm_id >= 0:
                with self.lock:
                    self.model.body_pos[palm_id] = self.default_hand_pos.copy()
                    self.model.body_quat[palm_id] = self.default_hand_quat.copy()
                print("[controls] Hand pose reset")
        except Exception as e:
            print(f"[controls] Error resetting hand: {e}")

    def get_hand_pos(self):
        """Return current palm body world position."""
        import mujoco
        palm_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "palm")
        if palm_id >= 0:
            return self.model.body_pos[palm_id].copy()
        return np.zeros(3)

    def set_hand_pos_axis(self, axis, value):
        """Set hand position on a single axis (slider-driven)."""
        import mujoco
        palm_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "palm")
        if palm_id >= 0:
            with self.lock:
                self.model.body_pos[palm_id][axis] = value

    def get_hand_euler(self):
        """Return current palm body Euler angles."""
        import mujoco
        palm_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "palm")
        if palm_id >= 0:
            return _quat_to_euler(self.model.body_quat[palm_id])
        return np.zeros(3)
        
    def set_hand_euler_axis(self, axis, value):
        """Set hand rotation on a single Euler axis."""
        import mujoco
        palm_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "palm")
        if palm_id >= 0:
            euler = self.get_hand_euler()
            euler[axis] = value
            with self.lock:
                self.model.body_quat[palm_id] = _euler_to_quat(euler)

    def get_object_pos(self, data):
        """Return current object position from qpos."""
        import mujoco
        obj_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "object")
        if obj_body_id < 0:
            return np.zeros(3)
        jnt_adr = self.model.body_jntadr[obj_body_id]
        if jnt_adr < 0:
            return self.model.body_pos[obj_body_id].copy()
        qpos_adr = self.model.jnt_qposadr[jnt_adr]
        return data.qpos[qpos_adr:qpos_adr + 3].copy()

    def set_object_pos_axis(self, data, axis, value):
        """Set object position on a single axis (slider-driven)."""
        import mujoco
        obj_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "object")
        if obj_body_id < 0:
            return
        jnt_adr = self.model.body_jntadr[obj_body_id]
        if jnt_adr < 0:
            with self.lock:
                self.model.body_pos[obj_body_id][axis] = value
            return
        qpos_adr = self.model.jnt_qposadr[jnt_adr]
        qvel_adr = self.model.jnt_dofadr[jnt_adr]
        with self.lock:
            data.qpos[qpos_adr + axis] = value
            data.qvel[qvel_adr + axis] = 0.0  # prevent drift

    def get_object_euler(self, data):
        """Return current object Euler angles from qpos."""
        import mujoco
        obj_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "object")
        if obj_body_id < 0:
            return np.zeros(3)
        jnt_adr = self.model.body_jntadr[obj_body_id]
        if jnt_adr < 0:
            return _quat_to_euler(self.model.body_quat[obj_body_id])
        qpos_adr = self.model.jnt_qposadr[jnt_adr]
        quat = data.qpos[qpos_adr + 3:qpos_adr + 7]
        return _quat_to_euler(quat)
        
    def set_object_euler_axis(self, data, axis, value):
        """Set object rotation on a single Euler axis."""
        import mujoco
        obj_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "object")
        if obj_body_id < 0:
            return
        jnt_adr = self.model.body_jntadr[obj_body_id]
        if jnt_adr < 0:
            euler = self.get_object_euler(data)
            euler[axis] = value
            with self.lock:
                self.model.body_quat[obj_body_id] = _euler_to_quat(euler)
            return
            
        qpos_adr = self.model.jnt_qposadr[jnt_adr]
        qvel_adr = self.model.jnt_dofadr[jnt_adr]
        euler = self.get_object_euler(data)
        euler[axis] = value
        with self.lock:
            data.qpos[qpos_adr + 3:qpos_adr + 7] = _euler_to_quat(euler)
            data.qvel[qvel_adr + 3:qvel_adr + 6] = 0.0  # prevent drift

    # -------------------------------------------------------------- #
    #  Object control methods                                         #
    # -------------------------------------------------------------- #

    def move_object(self, data, axis, direction):
        """Move the object along a world axis.

        Args:
            data: MuJoCo MjData instance.
            axis: 0=X, 1=Y, 2=Z.
            direction: +1 or -1.
        """
        import mujoco
        try:
            obj_body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "object"
            )
            if obj_body_id < 0:
                return
            jnt_adr = self.model.body_jntadr[obj_body_id]
            if jnt_adr < 0:
                with self.lock:
                    self.model.body_pos[obj_body_id][axis] += direction * self.move_step
                return
            qpos_adr = self.model.jnt_qposadr[jnt_adr]
            qvel_adr = self.model.jnt_dofadr[jnt_adr]
            with self.lock:
                data.qpos[qpos_adr + axis] += direction * self.move_step
                data.qvel[qvel_adr:qvel_adr + 6] = 0.0
        except Exception as e:
            print(f"[controls] Error moving object: {e}")

    def rotate_object(self, data, axis, direction):
        """Rotate the object around a world axis using small increments.

        Args:
            data: MuJoCo MjData instance.
            axis: 0=X (roll), 1=Y (pitch), 2=Z (yaw).
            direction: +1 or -1.
        """
        import mujoco
        try:
            obj_body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "object"
            )
            if obj_body_id < 0:
                return
            jnt_adr = self.model.body_jntadr[obj_body_id]
            if jnt_adr < 0:
                quat = self.model.body_quat[obj_body_id].copy()
                angle = direction * self.rot_step
                half = angle / 2.0
                dq = np.array([np.cos(half), 0.0, 0.0, 0.0])
                dq[1 + axis] = np.sin(half)
                new_quat = _quat_multiply(dq, quat)
                new_quat /= np.linalg.norm(new_quat)
                with self.lock:
                    self.model.body_quat[obj_body_id] = new_quat
                return
            qpos_adr = self.model.jnt_qposadr[jnt_adr]
            qvel_adr = self.model.jnt_dofadr[jnt_adr]
            quat = data.qpos[qpos_adr + 3: qpos_adr + 7].copy()
            angle = direction * self.rot_step
            half = angle / 2.0
            dq = np.array([np.cos(half), 0.0, 0.0, 0.0])
            dq[1 + axis] = np.sin(half)
            new_quat = _quat_multiply(dq, quat)
            new_quat /= np.linalg.norm(new_quat)
            with self.lock:
                data.qpos[qpos_adr + 3: qpos_adr + 7] = new_quat
                data.qvel[qvel_adr:qvel_adr + 6] = 0.0
        except Exception as e:
            print(f"[controls] Error rotating object: {e}")

    def reset_object_pose(self, data):
        """Reset the object to its default position and orientation.

        Args:
            data: MuJoCo MjData instance.
        """
        import mujoco
        try:
            obj_body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "object"
            )
            if obj_body_id < 0:
                return
            jnt_adr = self.model.body_jntadr[obj_body_id]
            quat = _euler_to_quat(self.default_object_euler)
            if jnt_adr >= 0:
                qpos_adr = self.model.jnt_qposadr[jnt_adr]
                qvel_adr = self.model.jnt_dofadr[jnt_adr]
                with self.lock:
                    data.qpos[qpos_adr:qpos_adr + 3] = self.default_object_pos.copy()
                    data.qpos[qpos_adr + 3:qpos_adr + 7] = quat
                    data.qvel[qvel_adr:qvel_adr + 6] = 0.0
            else:
                with self.lock:
                    self.model.body_pos[obj_body_id] = self.default_object_pos.copy()
                    self.model.body_quat[obj_body_id] = quat
            print("[controls] Object pose reset")
        except Exception as e:
            print(f"[controls] Error resetting object: {e}")

    # -------------------------------------------------------------- #
    #  Mouse interaction                                              #
    # -------------------------------------------------------------- #

    def handle_mouse_move(self, data, dx, dy, viewport_width, viewport_height):
        """Move the object in the XY plane based on mouse drag.
        
        Args:
            data: MuJoCo MjData instance.
            dx, dy: Mouse movement delta in pixels.
            viewport_width, viewport_height: Viewer dimensions.
        """
        import mujoco

        # Scale mouse pixels to world coordinates
        scale = 0.0005
        try:
            obj_body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "object"
            )
            if obj_body_id < 0:
                return

            jnt_adr = self.model.body_jntadr[obj_body_id]
            if jnt_adr < 0:
                return

            qpos_adr = self.model.jnt_qposadr[jnt_adr]
            data.qpos[qpos_adr + 0] += dx * scale   # X
            data.qpos[qpos_adr + 1] -= dy * scale   # Y (screen Y is inverted)
        except Exception:
            pass

    def handle_scroll(self, data, scroll_delta):
        """Move the object along the Z axis based on scroll wheel.
        
        Args:
            data: MuJoCo MjData instance.
            scroll_delta: Positive = up, negative = down.
        """
        import mujoco

        try:
            obj_body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "object"
            )
            if obj_body_id < 0:
                return

            jnt_adr = self.model.body_jntadr[obj_body_id]
            if jnt_adr < 0:
                return

            qpos_adr = self.model.jnt_qposadr[jnt_adr]
            data.qpos[qpos_adr + 2] += scroll_delta * 0.005  # Z
        except Exception:
            pass

    # -------------------------------------------------------------- #
    #  Information display                                            #
    # -------------------------------------------------------------- #

    def get_status_string(self, model, data, shape_name):
        """Build a status string for terminal display.
        
        Args:
            model: MuJoCo MjModel.
            data: MuJoCo MjData.
            shape_name: Current object shape name.
        
        Returns:
            Multi-line status string.
        """
        import mujoco

        lines = []
        lines.append(f"Shape: {shape_name}")
        lines.append(f"Speed: {self.closing_speed:.3f}")

        # Object position and orientation
        try:
            obj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
            if obj_id >= 0:
                pos = data.xpos[obj_id]
                quat = data.xquat[obj_id]
                lines.append(f"Obj pos: [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")
                lines.append(f"Obj quat: [{quat[0]:.3f}, {quat[1]:.3f}, "
                             f"{quat[2]:.3f}, {quat[3]:.3f}]")
        except Exception:
            pass

        # Contact count
        lines.append(f"Contacts: {data.ncon}")

        # Finger states
        finger_names = {1: "Index", 2: "Middle", 3: "Ring", 4: "Thumb"}
        states = " | ".join(
            f"{finger_names[f]}: {self.finger_states[f]}"
            for f in [1, 2, 3, 4]
        )
        lines.append(f"Fingers: {states}")

        return "\n".join(lines)


# ------------------------------------------------------------------ #
#  Utility functions                                                  #
# ------------------------------------------------------------------ #

def _quat_multiply(q1, q2):
    """Multiply two quaternions (w, x, y, z convention).
    
    Args:
        q1, q2: Quaternions as numpy arrays [w, x, y, z].
    
    Returns:
        Product quaternion as numpy array [w, x, y, z].
    """
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def _euler_to_quat(euler):
    """Convert Euler angles (roll, pitch, yaw) to quaternion (w, x, y, z).
    
    Uses the ZYX convention matching MuJoCo's default.
    
    Args:
        euler: Array-like [roll, pitch, yaw] in radians.
    
    Returns:
        Quaternion as numpy array [w, x, y, z].
    """
    roll, pitch, yaw = euler
    cr = np.cos(roll / 2)
    sr = np.sin(roll / 2)
    cp = np.cos(pitch / 2)
    sp = np.sin(pitch / 2)
    cy = np.cos(yaw / 2)
    sy = np.sin(yaw / 2)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    return np.array([w, x, y, z])

def _quat_to_euler(quat):
    """Convert quaternion [w, x, y, z] to Euler angles [roll, pitch, yaw]."""
    w, x, y, z = quat
    
    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = np.sign(sinp) * np.pi / 2 # use 90 degrees if out of range
    else:
        pitch = np.arcsin(sinp)

    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.array([roll, pitch, yaw])


def print_controls_help():
    """Print the keyboard controls reference to the terminal."""
    help_text = """
╔══════════════════════════════════════════════════════════════════╗
║                  ALLEGRO HAND SIMULATOR CONTROLS                ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  HAND CONTROL:                                                   ║
║    C .............. Close all fingers (grasp)                     ║
║    O .............. Open all fingers                              ║
║    1 / 2 / 3 / 4 . Close index / middle / ring / thumb           ║
║    Shift + 1..4 .. Open that specific finger                     ║
║    Q / E ......... Decrease / increase closing speed              ║
║                                                                  ║
║  OBJECT CONTROL:                                                 ║
║    W / S ......... Move object forward / backward (Y axis)       ║
║    A / D ......... Move object left / right (X axis)             ║
║    Z / X ......... Move object down / up (Z axis)                ║
║    I / K ......... Rotate object pitch                           ║
║    J / L ......... Rotate object yaw                             ║
║    U / O ......... Rotate object roll                            ║
║    T ............. Reset object to default pose                   ║
║                                                                  ║
║  MOUSE:                                                          ║
║    Left-drag ..... Move object in XY plane                       ║
║    Scroll ........ Move object along Z axis                      ║
║    Right-drag .... Rotate camera (default MuJoCo)                ║
║                                                                  ║
║  GENERAL:                                                        ║
║    P ............. Save current grasp pose to JSON                ║
║    R ............. Reset the entire simulation                    ║
║    ESC ........... Exit the simulator                             ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
"""
    print(help_text)

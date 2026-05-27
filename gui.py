"""
gui.py
------
Tkinter control panel for the Allegro Hand simulator.
Maximized window with multi-column layout: spawn mode, hand grasp,
finger controls, hand/object position sliders, size slider,
pause/play, and live status.
"""

import tkinter as tk
from tkinter import ttk
import time
import numpy as np
from PIL import ImageTk
from object_generator import get_available_shapes
from tactile_sensors import read_taxel_array, tactile_to_image

# ------------------------------------------------------------------ #
#  Dark color palette                                                  #
# ------------------------------------------------------------------ #
C = {
    "bg":        "#1a1a2e",
    "card":      "#1f2f50",
    "accent":    "#0f3460",
    "hl":        "#e94560",
    "green":     "#4ecca3",
    "yellow":    "#f0c040",
    "blue":      "#4aa3df",
    "text":      "#e0e0e0",
    "dim":       "#8892a0",
    "close_btn": "#c0392b",
    "open_btn":  "#27ae60",
    "act_btn":   "#2980b9",
    "rst_btn":   "#e67e22",
    "save_btn":  "#8e44ad",
    "panel":     "#16213e",
    "border":    "#2a3a5c",
    "pause":     "#d4ac0d",
}

FONT       = ("Segoe UI", 9)
FONT_BOLD  = ("Segoe UI", 9, "bold")
FONT_MONO  = ("Consolas", 9)
FONT_TITLE = ("Segoe UI Bold", 13)


def _btn(parent, text, cmd, bg=None, w=None):
    bg = bg or C["act_btn"]
    b = tk.Button(parent, text=text, command=cmd,
                  bg=bg, fg="white", activebackground=bg,
                  activeforeground="white", font=FONT_BOLD,
                  relief="flat", cursor="hand2", bd=0,
                  padx=4, pady=2, highlightthickness=0)
    if w:
        b.configure(width=w)
    return b


def _pos_slider(parent, label, from_, to_, resolution, variable, command):
    """Create a labeled position slider row."""
    row = tk.Frame(parent, bg=C["card"])
    row.pack(fill="x", pady=1)
    tk.Label(row, text=label, bg=C["card"], fg=C["text"],
             font=FONT_MONO, width=3, anchor="w").pack(side="left")
    s = tk.Scale(row, from_=from_, to=to_, resolution=resolution,
                 orient="horizontal", variable=variable,
                 command=command, bg=C["card"], fg=C["text"],
                 troughcolor=C["accent"], highlightthickness=0,
                 font=("Consolas", 7), length=200, sliderlength=12)
    s.pack(side="left", fill="x", expand=True)
    return s


# ================================================================== #
#  Main GUI class                                                      #
# ================================================================== #

class SimulatorGUI:

    def __init__(self, model, data, controller, viewer,
                 shape_name, shape_params, save_callback, reset_callback,
                 change_shape_cb, change_fixed_cb, tactile_settings=None):
        self.model = model
        self.data  = data
        self.ctrl  = controller
        self.viewer = viewer
        self.shape_name = shape_name
        self.shape_params = shape_params
        self.save_cb  = save_callback
        self.reset_cb = reset_callback
        self.change_shape_cb = change_shape_cb
        self.change_fixed_cb = change_fixed_cb
        self.tactile_settings = tactile_settings or {
            "mode": "none",
            "rows": 8,
            "cols": 8,
            "noise_std": 0.0,
        }

        # Flag to suppress slider → controller updates during refresh
        self._syncing = False
        self._last_tactile_preview = 0.0
        self._tactile_photo = None

        # Root window
        self.root = tk.Tk()
        self.root.title("Allegro Hand — Control Panel")
        self.root.configure(bg=C["bg"])
        self.root.state("zoomed")
        self.root.minsize(900, 500)

        # Build layout
        self._build_header()
        self._build_columns()

        # Update timer
        self._schedule_update()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ============================================================== #
    #  Header                                                         #
    # ============================================================== #

    def _build_header(self):
        f = tk.Frame(self.root, bg=C["bg"])
        f.pack(fill="x", padx=16, pady=(10, 2))
        tk.Label(f, text="🤖  Hand Simulator by Jim",
                 bg=C["bg"], fg=C["hl"], font=FONT_TITLE).pack(side="left")
        self.header_lbl = tk.Label(f, text=f"   Shape: {self.shape_name.upper()}   |   "
                      f"Actuators: {self.model.nu}   |   "
                      f"Bodies: {self.model.nbody}",
                 bg=C["bg"], fg=C["dim"], font=FONT)
        self.header_lbl.pack(side="left", padx=12)

    # ============================================================== #
    #  Multi-column grid                                              #
    # ============================================================== #

    def _build_columns(self):
        container = tk.Frame(self.root, bg=C["bg"])
        container.pack(fill="both", expand=True, padx=12, pady=6)
        for i in range(5):
            container.columnconfigure(i, weight=1)
        container.rowconfigure(0, weight=1)

        col0 = self._col(container, 0)
        self._build_spawn_and_grasp(col0)

        col1 = self._col(container, 1)
        self._build_finger_controls(col1)

        col2 = self._col(container, 2)
        self._build_hand_sliders(col2)

        col3 = self._col(container, 3)
        self._build_object_sliders(col3)

        col4 = self._col(container, 4)
        self._build_actions(col4)
        self._build_tactile_controls(col4)
        self._build_status(col4)

    def _col(self, parent, c):
        f = tk.Frame(parent, bg=C["bg"])
        f.grid(row=0, column=c, sticky="nsew", padx=4)
        return f

    def _section(self, parent, title):
        lf = tk.LabelFrame(parent, text=f"  {title}  ",
                           bg=C["card"], fg=C["hl"],
                           font=("Segoe UI Semibold", 10),
                           bd=1, relief="groove", padx=10, pady=8)
        lf.pack(fill="x", pady=4)
        return lf

    # ============================================================== #
    #  Column 0 — Spawn mode + Hand grasp + Speed                     #
    # ============================================================== #

    def _build_spawn_and_grasp(self, parent):
        # Shape Selector
        sec_s = self._section(parent, "Object Shape")
        self.shape_var = tk.StringVar(value=self.shape_name)
        shapes = get_available_shapes()
        cb = ttk.Combobox(sec_s, textvariable=self.shape_var, values=shapes,
                          state="readonly", font=FONT)
        cb.pack(fill="x", pady=2)
        cb.bind("<<ComboboxSelected>>", lambda e: self.change_shape_cb(self.shape_var.get()))

        # Spawn mode
        sec0 = self._section(parent, "Spawn Mode")
        self.spawn_var = tk.StringVar(value=self.ctrl.spawn_mode)
        for mode, label, desc in [("hand", "🖐  In Hand", "Between fingers"),
                                   ("table", "🪑  On Table", "On table surface")]:
            row = tk.Frame(sec0, bg=C["card"])
            row.pack(fill="x", pady=1)
            tk.Radiobutton(row, text=label, variable=self.spawn_var,
                           value=mode, command=self._on_spawn_change,
                           bg=C["card"], fg=C["text"], selectcolor=C["accent"],
                           activebackground=C["card"], activeforeground=C["hl"],
                           font=FONT_BOLD, highlightthickness=0).pack(side="left")
            tk.Label(row, text=f"  {desc}", bg=C["card"], fg=C["dim"],
                     font=("Segoe UI", 8)).pack(side="left")
        self.spawn_lbl = tk.Label(sec0, text=f"Mode: {self.ctrl.spawn_mode.upper()}",
                                  bg=C["card"], fg=C["green"],
                                  font=("Consolas", 9, "bold"))
        self.spawn_lbl.pack(anchor="w", pady=(4, 0))

        # Fixed in Space
        self.fixed_var = tk.BooleanVar(value=self.shape_params.get("is_fixed", False))
        cb_fixed = tk.Checkbutton(sec0, text="🔒  Fixed in Space (No physics)",
                                  variable=self.fixed_var,
                                  command=self._on_fixed_toggle,
                                  bg=C["card"], fg=C["hl"], selectcolor=C["bg"],
                                  activebackground=C["card"], activeforeground=C["hl"],
                                  font=FONT_BOLD)
        cb_fixed.pack(anchor="w", pady=(4, 2))

        # Grasp
        sec = self._section(parent, "Hand Grasp")
        _btn(sec, "✊  Close All", lambda: self.ctrl.close_all_fingers(),
             C["close_btn"], 18).pack(fill="x", pady=2)
        _btn(sec, "🖐  Open All", lambda: self.ctrl.open_all_fingers(),
             C["open_btn"], 18).pack(fill="x", pady=2)

        # Speed slider
        sec2 = self._section(parent, "Closing Speed")
        self.speed_var = tk.DoubleVar(value=self.ctrl.closing_speed)
        self.speed_lbl = tk.Label(sec2, text=f"{self.ctrl.closing_speed:.3f}",
                                  bg=C["card"], fg=C["yellow"],
                                  font=("Consolas", 12, "bold"))
        self.speed_lbl.pack(anchor="w")
        tk.Scale(sec2, from_=0.005, to=0.15, resolution=0.005,
                 orient="horizontal", variable=self.speed_var,
                 command=self._on_speed, bg=C["card"], fg=C["text"],
                 troughcolor=C["accent"], highlightthickness=0,
                 font=("Consolas", 8)).pack(fill="x")

    def _on_spawn_change(self):
        mode = self.spawn_var.get()
        self.ctrl.set_spawn_mode(mode, self.data)
        self.spawn_lbl.config(text=f"Mode: {mode.upper()}")
        
    def _on_fixed_toggle(self):
        self.change_fixed_cb(self.fixed_var.get())

    def _on_speed(self, v):
        self.ctrl.closing_speed = float(v)
        self.speed_lbl.config(text=f"{float(v):.3f}")

    # ============================================================== #
    #  Column 1 — Individual fingers                                  #
    # ============================================================== #

    def _build_finger_controls(self, parent):
        sec = self._section(parent, "Joint Angles (rad)")
        info = [(1, "Index", "☝", [0,1,2,3]), 
                (2, "Middle", "✌", [4,5,6,7]),
                (3, "Ring", "💍", [8,9,10,11]), 
                (4, "Thumb", "👍", [12,13,14,15])]
                
        self.joint_vars = {}
        self.finger_labels = {}
        
        for n, name, icon, actuators in info:
            f_frame = tk.Frame(sec, bg=C["card"])
            f_frame.pack(fill="x", pady=(2, 6))
            
            # Header with Open/Close
            hdr = tk.Frame(f_frame, bg=C["card"])
            hdr.pack(fill="x", pady=1)
            tk.Label(hdr, text=f"{icon} {name}", bg=C["card"], fg=C["text"],
                     font=FONT_BOLD, width=8, anchor="w").pack(side="left")
            
            sl = tk.Label(hdr, text="OPEN", width=5, bg=C["card"],
                          fg=C["green"], font=("Consolas", 8, "bold"))
            sl.pack(side="left", padx=2)
            self.finger_labels[n] = sl
            
            _btn(hdr, "Close", lambda i=n: self.ctrl.close_finger(i),
                 C["close_btn"], 5).pack(side="left", padx=2)
            _btn(hdr, "Open", lambda i=n: self.ctrl.open_finger(i),
                 C["open_btn"], 5).pack(side="left", padx=2)
                 
            # 4 Joint sliders
            for j_idx, act_id in enumerate(actuators):
                var = tk.DoubleVar(value=0.0)
                self.joint_vars[act_id] = var
                _pos_slider(f_frame, f"J{j_idx}:", -0.5, 1.6, 0.02, var,
                            lambda v, a=act_id: self._on_joint_slider(a, v))
                            
    def _on_joint_slider(self, act_id, v):
        if self._syncing:
            return
        self.ctrl.set_joint_target(act_id, float(v))

    # ============================================================== #
    #  Column 2 — Hand position + rotation sliders                    #
    # ============================================================== #

    def _build_hand_sliders(self, parent):
        sec = self._section(parent, "Hand Position")
        hp = self.ctrl.get_hand_pos()

        self.hand_x = tk.DoubleVar(value=hp[0])
        self.hand_y = tk.DoubleVar(value=hp[1])
        self.hand_z = tk.DoubleVar(value=hp[2])

        _pos_slider(sec, "X:", -0.20, 0.20, 0.002, self.hand_x,
                    lambda v: self._on_hand_slider(0, v))
        _pos_slider(sec, "Y:", -0.20, 0.20, 0.002, self.hand_y,
                    lambda v: self._on_hand_slider(1, v))
        _pos_slider(sec, "Z:", -0.15, 0.25, 0.002, self.hand_z,
                    lambda v: self._on_hand_slider(2, v))

        self.hand_pos_lbl = tk.Label(sec, text="", bg=C["card"],
                                     fg=C["blue"], font=FONT_MONO)
        self.hand_pos_lbl.pack(anchor="w", pady=(2, 0))

        _btn(sec, "🔄  Reset Hand Pose",
             lambda: self.ctrl.reset_hand_pose(self.data),
             C["rst_btn"], 22).pack(fill="x", pady=(6, 2))

        # Rotation
        sec2 = self._section(parent, "Hand Rotation (Euler)")
        he = self.ctrl.get_hand_euler()

        self.hand_roll = tk.DoubleVar(value=he[0])
        self.hand_pitch = tk.DoubleVar(value=he[1])
        self.hand_yaw = tk.DoubleVar(value=he[2])

        _pos_slider(sec2, "R:", -3.14, 3.14, 0.05, self.hand_roll,
                    lambda v: self._on_hand_rot_slider(0, v))
        _pos_slider(sec2, "P:", -3.14, 3.14, 0.05, self.hand_pitch,
                    lambda v: self._on_hand_rot_slider(1, v))
        _pos_slider(sec2, "Y:", -3.14, 3.14, 0.05, self.hand_yaw,
                    lambda v: self._on_hand_rot_slider(2, v))

    def _on_hand_slider(self, axis, v):
        if self._syncing:
            return
        self.ctrl.set_hand_pos_axis(axis, float(v))
        
    def _on_hand_rot_slider(self, axis, v):
        if self._syncing:
            return
        self.ctrl.set_hand_euler_axis(axis, float(v))

    # ============================================================== #
    #  Column 3 — Object position + size sliders + rotation           #
    # ============================================================== #

    def _build_object_sliders(self, parent):
        sec = self._section(parent, "Object Position")
        op = self.ctrl.get_object_pos(self.data)

        self.obj_x = tk.DoubleVar(value=op[0])
        self.obj_y = tk.DoubleVar(value=op[1])
        self.obj_z = tk.DoubleVar(value=op[2])

        _pos_slider(sec, "X:", -0.20, 0.20, 0.002, self.obj_x,
                    lambda v: self._on_obj_slider(0, v))
        _pos_slider(sec, "Y:", -0.20, 0.20, 0.002, self.obj_y,
                    lambda v: self._on_obj_slider(1, v))
        _pos_slider(sec, "Z:", -0.15, 0.25, 0.002, self.obj_z,
                    lambda v: self._on_obj_slider(2, v))

        self.obj_pos_lbl = tk.Label(sec, text="", bg=C["card"],
                                    fg=C["blue"], font=FONT_MONO)
        self.obj_pos_lbl.pack(anchor="w", pady=(2, 0))

        _btn(sec, "🔄  Reset Object Pose",
             lambda: self.ctrl.reset_object_pose(self.data),
             C["rst_btn"], 22).pack(fill="x", pady=(6, 2))

        # Object size sliders
        sec_sz = self._section(parent, "Object Size")
        self.scale_vars = [
            tk.DoubleVar(value=self.ctrl.object_scale[0]),
            tk.DoubleVar(value=self.ctrl.object_scale[1]),
            tk.DoubleVar(value=self.ctrl.object_scale[2])
        ]
        _pos_slider(sec_sz, "X:", 0.25, 3.0, 0.05, self.scale_vars[0],
                    lambda v: self._on_scale(0, v))
        _pos_slider(sec_sz, "Y:", 0.25, 3.0, 0.05, self.scale_vars[1],
                    lambda v: self._on_scale(1, v))
        _pos_slider(sec_sz, "Z:", 0.25, 3.0, 0.05, self.scale_vars[2],
                    lambda v: self._on_scale(2, v))

        # Rotation
        sec2 = self._section(parent, "Object Rotation (Euler)")
        oe = self.ctrl.get_object_euler(self.data)

        self.obj_roll = tk.DoubleVar(value=oe[0])
        self.obj_pitch = tk.DoubleVar(value=oe[1])
        self.obj_yaw = tk.DoubleVar(value=oe[2])

        _pos_slider(sec2, "R:", -3.14, 3.14, 0.05, self.obj_roll,
                    lambda v: self._on_obj_rot_slider(0, v))
        _pos_slider(sec2, "P:", -3.14, 3.14, 0.05, self.obj_pitch,
                    lambda v: self._on_obj_rot_slider(1, v))
        _pos_slider(sec2, "Y:", -3.14, 3.14, 0.05, self.obj_yaw,
                    lambda v: self._on_obj_rot_slider(2, v))

    def _on_obj_slider(self, axis, v):
        if self._syncing:
            return
        self.ctrl.set_object_pos_axis(self.data, axis, float(v))
        
    def _on_obj_rot_slider(self, axis, v):
        if self._syncing:
            return
        self.ctrl.set_object_euler_axis(self.data, axis, float(v))

    def _on_scale(self, axis, v):
        if self._syncing:
            return
        self.ctrl.set_object_scale_axis(self.data, axis, float(v))

    # ============================================================== #
    #  Column 4 — Actions + Pause + Status                           #
    # ============================================================== #

    def _build_actions(self, parent):
        sec = self._section(parent, "Simulation")

        # Pause / Play toggle
        self.pause_btn = tk.Button(
            sec, text="⏸  Pause", command=self._toggle_pause,
            bg=C["pause"], fg="black", activebackground=C["pause"],
            font=("Segoe UI", 11, "bold"),
            relief="flat", cursor="hand2", bd=0,
            padx=8, pady=4, highlightthickness=0, width=20)
        self.pause_btn.pack(fill="x", pady=(2, 6))

        self.pause_status = tk.Label(sec, text="▶  RUNNING",
                                     bg=C["card"], fg=C["green"],
                                     font=("Consolas", 10, "bold"))
        self.pause_status.pack(anchor="w", pady=(0, 6))

        # Save / Reset
        _btn(sec, "💾  Save Grasp  (P)", self.save_cb,
             C["save_btn"], 22).pack(fill="x", pady=2)
        _btn(sec, "🔁  Reset Simulation  (R)", self.reset_cb,
             C["rst_btn"], 22).pack(fill="x", pady=2)

    def _toggle_pause(self):
        self.ctrl.paused = not self.ctrl.paused
        if self.ctrl.paused:
            self.pause_btn.config(text="▶  Play", bg=C["green"])
            self.pause_status.config(text="⏸  PAUSED", fg=C["yellow"])
        else:
            self.pause_btn.config(text="⏸  Pause", bg=C["pause"])
            self.pause_status.config(text="▶  RUNNING", fg=C["green"])

    def _build_tactile_controls(self, parent):
        sec = self._section(parent, "Tactile Sensors")

        self.tactile_enabled = tk.BooleanVar(
            value=self.tactile_settings.get("mode") == "taxel"
        )
        tk.Checkbutton(
            sec, text="Enable taxel logging",
            variable=self.tactile_enabled,
            command=self._on_tactile_settings_change,
            bg=C["card"], fg=C["text"], selectcolor=C["bg"],
            activebackground=C["card"], activeforeground=C["hl"],
            font=FONT_BOLD,
        ).pack(anchor="w", pady=(0, 4))

        grid = tk.Frame(sec, bg=C["card"])
        grid.pack(fill="x", pady=2)
        self.taxel_rows_var = tk.IntVar(value=int(self.tactile_settings.get("rows", 8)))
        self.taxel_cols_var = tk.IntVar(value=int(self.tactile_settings.get("cols", 8)))
        self.taxel_noise_var = tk.DoubleVar(value=float(self.tactile_settings.get("noise_std", 0.0)))

        tk.Label(grid, text="Rows", bg=C["card"], fg=C["dim"], font=FONT).grid(row=0, column=0, sticky="w")
        tk.Spinbox(
            grid, from_=2, to=24, textvariable=self.taxel_rows_var,
            width=5, command=self._on_tactile_settings_change,
            bg=C["panel"], fg=C["text"], insertbackground=C["text"],
            font=FONT_MONO,
        ).grid(row=0, column=1, sticky="w", padx=(4, 12))

        tk.Label(grid, text="Cols", bg=C["card"], fg=C["dim"], font=FONT).grid(row=0, column=2, sticky="w")
        tk.Spinbox(
            grid, from_=2, to=24, textvariable=self.taxel_cols_var,
            width=5, command=self._on_tactile_settings_change,
            bg=C["panel"], fg=C["text"], insertbackground=C["text"],
            font=FONT_MONO,
        ).grid(row=0, column=3, sticky="w", padx=(4, 0))

        row_noise = tk.Frame(sec, bg=C["card"])
        row_noise.pack(fill="x", pady=(3, 4))
        tk.Label(row_noise, text="Noise", bg=C["card"], fg=C["dim"], font=FONT).pack(side="left")
        tk.Entry(
            row_noise, textvariable=self.taxel_noise_var,
            width=7, bg=C["panel"], fg=C["text"], insertbackground=C["text"],
            font=FONT_MONO,
        ).pack(side="left", padx=(6, 0))
        _btn(row_noise, "Apply", self._on_tactile_settings_change, C["act_btn"], 6).pack(side="left", padx=6)

        _btn(sec, "Refresh Sensor Preview", lambda: self._refresh_tactile_preview(force=True),
             C["blue"], 22).pack(fill="x", pady=(2, 4))

        self.tactile_preview_lbl = tk.Label(sec, bg=C["card"], bd=0)
        self.tactile_preview_lbl.pack(anchor="center", pady=(6, 4))
        self.tactile_summary_lbl = tk.Label(
            sec, text="", bg=C["card"], fg=C["dim"],
            font=("Segoe UI", 8), justify="left", wraplength=250
        )
        self.tactile_summary_lbl.pack(anchor="w")
        self._on_tactile_settings_change()

    def _on_tactile_settings_change(self):
        mode = "taxel" if self.tactile_enabled.get() else "none"
        self.tactile_settings["mode"] = mode
        self.tactile_settings["rows"] = max(2, int(self.taxel_rows_var.get()))
        self.tactile_settings["cols"] = max(2, int(self.taxel_cols_var.get()))
        self.tactile_settings["noise_std"] = max(0.0, float(self.taxel_noise_var.get()))
        self._refresh_tactile_preview(force=True)

    def _refresh_tactile_preview(self, force=False):
        if not hasattr(self, "tactile_preview_lbl"):
            return
        if self.tactile_settings.get("mode") != "taxel":
            self.tactile_preview_lbl.config(image="")
            self._tactile_photo = None
            self.tactile_summary_lbl.config(text="Taxel logging is off.")
            return

        now = time.time()
        if not force and now - self._last_tactile_preview < 0.5:
            return
        self._last_tactile_preview = now

        try:
            rows = int(self.tactile_settings.get("rows", 8))
            cols = int(self.tactile_settings.get("cols", 8))
            tactile = read_taxel_array(
                self.model, self.data,
                rows=rows,
                cols=cols,
                noise_std=float(self.tactile_settings.get("noise_std", 0.0)),
            )
            cell_size = max(8, min(18, 144 // max(rows, cols)))
            image = tactile_to_image(tactile, cell_size=cell_size, padding=12, gap=12)
            if image is not None:
                self._tactile_photo = ImageTk.PhotoImage(image)
                self.tactile_preview_lbl.config(image=self._tactile_photo)
            self.tactile_summary_lbl.config(
                text=(
                    f"{rows}x{cols} taxels per finger\n"
                    "Order: ring, middle, index, thumb\n"
                    f"Active: {tactile['active_taxels']}  "
                    f"Force: {tactile['total_force']:.3f} N"
                )
            )
        except Exception as exc:
            self.tactile_summary_lbl.config(text=f"Tactile preview error: {exc}")

    def _build_status(self, parent):
        sec = self._section(parent, "Live Status")
        self.status_text = tk.Text(sec, height=18, width=52,
                                   bg=C["panel"], fg=C["text"],
                                   font=FONT_MONO, relief="flat", bd=0,
                                   highlightthickness=0, state="disabled",
                                   wrap="none")
        self.status_text.pack(fill="both", expand=True, pady=2)

    # ============================================================== #
    #  Periodic update (~10 Hz)                                       #
    # ============================================================== #

    def _schedule_update(self):
        self._refresh_status()
        self._refresh_finger_labels()
        self._sync_speed()
        self._sync_sliders()
        self._refresh_tactile_preview()

        if self.viewer is not None and not self.viewer.is_running():
            self.root.quit()
            return
        self.root.after(100, self._schedule_update)

    def _refresh_status(self):
        import mujoco
        paused_str = "PAUSED" if self.ctrl.paused else "RUNNING"
        lines = [f"State    : {paused_str}",
                 f"Shape    : {self.shape_name}",
                 f"Spawn    : {self.ctrl.spawn_mode}",
                 f"Scale XYZ: [{self.ctrl.object_scale[0]:.2f}, {self.ctrl.object_scale[1]:.2f}, {self.ctrl.object_scale[2]:.2f}]",
                 f"Speed    : {self.ctrl.closing_speed:.3f}"]
        try:
            oid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "object")
            if oid >= 0:
                p = self.data.xpos[oid]
                q = self.data.xquat[oid]
                lines.append(f"Obj pos  : [{p[0]:+.4f} {p[1]:+.4f} {p[2]:+.4f}]")
                lines.append(f"Obj quat : [{q[0]:.3f} {q[1]:.3f} {q[2]:.3f} {q[3]:.3f}]")
        except Exception:
            pass
        lines.append(f"Contacts : {self.data.ncon}")
        lines.append("")
        lines.append("─── Joint angles (rad) ───")
        info = [("Index", [0,1,2,3]), 
                ("Middle", [4,5,6,7]),
                ("Ring", [8,9,10,11]), 
                ("Thumb", [12,13,14,15])]
        
        for name, actuators in info:
            vals = []
            for act_id in actuators:
                jnt_id = self.model.actuator_trnid[act_id, 0]
                qpos_adr = self.model.jnt_qposadr[jnt_id]
                val = self.data.qpos[qpos_adr]
                jnt_name = self.model.joint(jnt_id).name
                vals.append(f"{jnt_name}={val:+.2f}")
            lines.append(f"  {name:6s}: " + " ".join(vals))

        self.status_text.config(state="normal")
        self.status_text.delete("1.0", "end")
        self.status_text.insert("1.0", "\n".join(lines))
        self.status_text.config(state="disabled")

    def _refresh_finger_labels(self):
        for n, lbl in self.finger_labels.items():
            st = self.ctrl.finger_states.get(n, "open")
            if st == "close":
                lbl.config(text="CLOSE", fg=C["hl"])
            else:
                lbl.config(text="OPEN", fg=C["green"])

    def _sync_speed(self):
        cur = self.ctrl.closing_speed
        if abs(self.speed_var.get() - cur) > 0.001:
            self.speed_var.set(cur)
            self.speed_lbl.config(text=f"{cur:.3f}")

    def _sync_sliders(self):
        """Keep sliders in sync with the actual model/data positions."""
        self._syncing = True  # prevent feedback loop

        # Hand position and rotation
        hp = self.ctrl.get_hand_pos()
        self.hand_x.set(round(hp[0], 3))
        self.hand_y.set(round(hp[1], 3))
        self.hand_z.set(round(hp[2], 3))
        self.hand_pos_lbl.config(
            text=f"[{hp[0]:+.4f} {hp[1]:+.4f} {hp[2]:+.4f}]")
            
        he = self.ctrl.get_hand_euler()
        self.hand_roll.set(round(he[0], 2))
        self.hand_pitch.set(round(he[1], 2))
        self.hand_yaw.set(round(he[2], 2))

        # Object position and rotation
        op = self.ctrl.get_object_pos(self.data)
        self.obj_x.set(round(op[0], 3))
        self.obj_y.set(round(op[1], 3))
        self.obj_z.set(round(op[2], 3))
        self.obj_pos_lbl.config(
            text=f"[{op[0]:+.4f} {op[1]:+.4f} {op[2]:+.4f}]")
            
        oe = self.ctrl.get_object_euler(self.data)
        self.obj_roll.set(round(oe[0], 2))
        self.obj_pitch.set(round(oe[1], 2))
        self.obj_yaw.set(round(oe[2], 2))
        
        # Sync joints
        for act_id, var in self.joint_vars.items():
            current_target = self.ctrl.ctrl_targets[act_id]
            if abs(var.get() - current_target) > 0.005:
                var.set(round(current_target, 3))

        self._syncing = False

    def update_sim(self, model, data, controller, viewer, shape_name):
        """Update the internal pointers when the model is hot-swapped."""
        self.model = model
        self.data = data
        self.ctrl = controller
        self.viewer = viewer
        self.shape_name = shape_name

        self.header_lbl.config(
            text=f"   Shape: {self.shape_name.upper()}   |   "
                 f"Actuators: {self.model.nu}   |   "
                 f"Bodies: {self.model.nbody}"
        )
        
        self._syncing = True
        self.spawn_var.set(self.ctrl.spawn_mode)
        self.spawn_lbl.config(text=f"Mode: {self.ctrl.spawn_mode.upper()}")
        self.speed_var.set(self.ctrl.closing_speed)
        
        self.scale_vars[0].set(self.ctrl.object_scale[0])
        self.scale_vars[1].set(self.ctrl.object_scale[1])
        self.scale_vars[2].set(self.ctrl.object_scale[2])
        
        self.pause_btn.config(text="⏸  Pause", bg=C["pause"])
        self.pause_status.config(text="▶  RUNNING", fg=C["green"])
        self.shape_var.set(shape_name)
        self._syncing = False
        self._refresh_tactile_preview(force=True)

    # ============================================================== #
    #  Lifecycle                                                       #
    # ============================================================== #

    def _on_close(self):
        self.root.quit()
        self.root.destroy()

    def run(self):
        self.root.mainloop()

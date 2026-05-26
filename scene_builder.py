"""
scene_builder.py
----------------
Builds a temporary MuJoCo XML scene that combines:
  - The Allegro Hand model (via <include>)
  - A selected primitive object
  - Lighting, camera, floor, and materials

The generated file is written to the same directory as right_hand.xml
so that mesh paths resolve correctly:
    mujoco_menagerie/wonik_allegro/generated_scene.xml
"""

import os
import sys

from object_generator import generate_object_xml, get_available_shapes


# ------------------------------------------------------------------ #
#  Paths                                                              #
# ------------------------------------------------------------------ #

# Directory where this script lives (project root)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Path to the wonik_allegro directory (where all model files live)
ALLEGRO_DIR = os.path.join(
    _SCRIPT_DIR, "mujoco_menagerie", "wonik_allegro"
)

# Path to the Allegro Hand model
HAND_MODEL_PATH = os.path.join(ALLEGRO_DIR, "right_hand.xml")

# Path to the scene file that ships with the menagerie
SCENE_SOURCE = os.path.join(ALLEGRO_DIR, "scene_right.xml")

# Output path for the generated scene — must be in the same directory
# as right_hand.xml so that meshdir="assets" resolves correctly.
GENERATED_SCENE_PATH = os.path.join(ALLEGRO_DIR, "generated_scene.xml")


# ------------------------------------------------------------------ #
#  Scene template                                                     #
# ------------------------------------------------------------------ #

# This template mirrors the structure of the original scene_right.xml.
# The <include> pulls in right_hand.xml, which has its own <compiler>
# with meshdir="assets" — this works because the generated scene sits
# in the same directory as right_hand.xml.

SCENE_TEMPLATE = """\
<mujoco model="allegro_hand_grasp_scene">

  <!-- Include the Allegro right-hand model (same directory) -->
  <include file="right_hand.xml"/>

  <!-- Statistics for viewer framing -->
  <statistic center="0 0 0" extent="0.3"/>

  <!-- ============================================================ -->
  <!--  Visual settings                                              -->
  <!-- ============================================================ -->
  <visual>
    <rgba haze="0.15 0.25 0.35 1"/>
    <quality shadowsize="8192"/>
    <global azimuth="130" elevation="-40"/>
  </visual>

  <!-- ============================================================ -->
  <!--  Assets: textures and materials                               -->
  <!-- ============================================================ -->
  <asset>
    <!-- Skybox gradient -->
    <texture type="skybox" builtin="gradient"
             rgb1="0.3 0.5 0.7" rgb2="0 0 0"
             width="512" height="3072"/>

    <!-- Checkerboard ground -->
    <texture type="2d" name="groundplane" builtin="checker"
             mark="edge"
             rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
             markrgb="0.8 0.8 0.8"
             width="300" height="300"/>

    <material name="groundplane" texture="groundplane"
              texuniform="true" texrepeat="5 5"
              reflectance="0.2"/>
  </asset>

  <!-- ============================================================ -->
  <!--  World: lights, floor, camera, and the grasping object        -->
  <!-- ============================================================ -->
  <worldbody>
    <!-- Ambient + directional lights -->
    <light pos="0 0 1"/>
    <light pos="0.3 0 1.5" dir="0 0 -1" directional="true"/>
    <light pos="-0.3 0.3 0.8" dir="0.3 -0.3 -0.8" directional="false"
           diffuse="0.4 0.4 0.4"/>

    <!-- Ground plane -->
    <geom name="floor" pos="0 0 -0.15" size="0 0 0.05"
          type="plane" material="groundplane"/>

    <!-- Table: surface at z = -0.04 -->
    <body name="table" pos="0 0 -0.055">
      <geom name="tabletop" type="box" size="0.25 0.18 0.015"
            rgba="0.55 0.42 0.32 1" mass="0" condim="6"
            friction="0.8 0.005 0.005"/>
      <geom name="leg_fl" type="box" size="0.012 0.012 0.04"
            pos="-0.22 -0.15 -0.055" rgba="0.48 0.37 0.28 1" mass="0"/>
      <geom name="leg_fr" type="box" size="0.012 0.012 0.04"
            pos="0.22 -0.15 -0.055" rgba="0.48 0.37 0.28 1" mass="0"/>
      <geom name="leg_bl" type="box" size="0.012 0.012 0.04"
            pos="-0.22 0.15 -0.055" rgba="0.48 0.37 0.28 1" mass="0"/>
      <geom name="leg_br" type="box" size="0.012 0.012 0.04"
            pos="0.22 0.15 -0.055" rgba="0.48 0.37 0.28 1" mass="0"/>
    </body>

    <!-- Fixed tracking camera -->
    <camera name="track_cam" pos="0.15 -0.25 0.2"
            xyaxes="0.85 0.52 0 -0.18 0.3 0.94"/>

    <!-- ======== Grasping object (inserted by scene builder) ======== -->
{object_xml}
  </worldbody>

</mujoco>
"""


# ------------------------------------------------------------------ #
#  Builder function                                                   #
# ------------------------------------------------------------------ #

def build_scene(shape="cylinder", output_path=None, **object_kwargs):
    """Create a complete MuJoCo XML scene and write it to disk.
    
    The generated scene is placed alongside right_hand.xml so that
    the mesh asset paths resolve correctly.
    
    Args:
        shape: Primitive shape name (see object_generator.get_available_shapes()).
        output_path: Where to write the XML. Defaults to GENERATED_SCENE_PATH.
        **object_kwargs: Overrides for the object generator (size, mass, etc.).
    
    Returns:
        The absolute path of the generated scene file.
    
    Raises:
        FileNotFoundError: If the Allegro Hand model cannot be found.
        ValueError: If the shape name is not recognized.
    """
    # --- Validate that the hand model exists --- #
    if not os.path.isfile(HAND_MODEL_PATH):
        raise FileNotFoundError(
            f"Allegro Hand model not found at:\n  {HAND_MODEL_PATH}\n"
            f"Make sure the mujoco_menagerie folder is in the project root."
        )

    if output_path is None:
        output_path = GENERATED_SCENE_PATH

    # --- Generate the object XML snippet --- #
    object_xml = generate_object_xml(shape, **object_kwargs)

    # --- Fill the template --- #
    scene_xml = SCENE_TEMPLATE.format(
        object_xml=object_xml,
    )

    # --- Write to disk --- #
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(scene_xml)

    print(f"[scene_builder] Scene written to: {output_path}")
    print(f"[scene_builder] Shape: {shape}")
    return os.path.abspath(output_path)


# ------------------------------------------------------------------ #
#  Quick test                                                         #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    shape_arg = sys.argv[1] if len(sys.argv) > 1 else "cylinder"
    path = build_scene(shape=shape_arg)
    print(f"\nGenerated scene for '{shape_arg}' at:\n  {path}")
    print(f"\nAvailable shapes: {', '.join(get_available_shapes())}")

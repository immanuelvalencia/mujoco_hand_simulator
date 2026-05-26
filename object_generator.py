"""
object_generator.py
-------------------
Generates MuJoCo XML snippets for primitive grasping objects.

Supported shapes:
    box, sphere, cylinder, capsule, ellipsoid,
    cube, pipe, disk, block

Each generator returns an XML string that can be embedded inside
the <worldbody> element of a MuJoCo scene.
"""


def _format_vec(values):
    """Convert a list/tuple of numbers to a space-separated string."""
    return " ".join(f"{v:.6g}" for v in values)


# ------------------------------------------------------------------ #
#  Individual shape generators                                       #
# ------------------------------------------------------------------ #

def generate_box(size=(0.04, 0.04, 0.04), mass=0.05, pos=(0.015, 0, 0.085),
                 euler=(-1.5708, 0, 0), friction=(0.7, 0.002, 0.002),
                 rgba=(0.4, 0.7, 0.9, 1), is_fixed=False):
    """Generate a box geom XML snippet.
    
    Args:
        size: Half-sizes in (x, y, z).
        mass: Object mass in kg.
        pos: Object position (x, y, z).
        euler: Object rotation in radians (roll, pitch, yaw).
        friction: Sliding, torsional, rolling friction.
        rgba: Color as (r, g, b, a).
    
    Returns:
        XML string for the box body.
    """
    return f"""
    <!-- Box object for grasping -->
    <body name="object" pos="{_format_vec(pos)}" euler="{_format_vec(euler)}">
      {"" if is_fixed else "<freejoint/>"}
      <geom name="grasp_object"
            type="box"
            size="{_format_vec(size)}"
            rgba="{_format_vec(rgba)}"
            condim="6"
            priority="1"
            friction="{_format_vec(friction)}"
            mass="{mass}"/>
    </body>"""


def generate_sphere(radius=0.035, mass=0.05, pos=(0.015, 0, 0.085),
                    euler=(-1.5708, 0, 0), friction=(0.7, 0.002, 0.002),
                    rgba=(0.9, 0.5, 0.3, 1), is_fixed=False):
    """Generate a sphere geom XML snippet."""
    return f"""
    <!-- Sphere object for grasping -->
    <body name="object" pos="{_format_vec(pos)}" euler="{_format_vec(euler)}">
      {"" if is_fixed else "<freejoint/>"}
      <geom name="grasp_object"
            type="sphere"
            size="{radius}"
            rgba="{_format_vec(rgba)}"
            condim="6"
            priority="1"
            friction="{_format_vec(friction)}"
            mass="{mass}"/>
    </body>"""


def generate_cylinder(radius=0.025, length=0.06, mass=0.05,
                      pos=(0.015, 0, 0.085), euler=(-1.5708, 0, 0),
                      friction=(0.7, 0.002, 0.002), rgba=(0.5, 0.7, 0.5, 1), is_fixed=False):
    """Generate a cylinder geom XML snippet.
    
    MuJoCo cylinder size = (radius, half_length).
    """
    half_length = length / 2.0
    return f"""
    <!-- Cylinder object for grasping -->
    <body name="object" pos="{_format_vec(pos)}" euler="{_format_vec(euler)}">
      {"" if is_fixed else "<freejoint/>"}
      <geom name="grasp_object"
            type="cylinder"
            size="{radius} {half_length}"
            rgba="{_format_vec(rgba)}"
            condim="6"
            priority="1"
            friction="{_format_vec(friction)}"
            mass="{mass}"/>
    </body>"""


def generate_capsule(radius=0.02, length=0.08, mass=0.05,
                     pos=(0.015, 0, 0.085), euler=(-1.5708, 0, 0),
                     friction=(0.7, 0.002, 0.002), rgba=(0.7, 0.4, 0.8, 1), is_fixed=False):
    """Generate a capsule geom XML snippet.
    
    MuJoCo capsule size = (radius, half_length).
    """
    half_length = length / 2.0
    return f"""
    <!-- Capsule object for grasping -->
    <body name="object" pos="{_format_vec(pos)}" euler="{_format_vec(euler)}">
      {"" if is_fixed else "<freejoint/>"}
      <geom name="grasp_object"
            type="capsule"
            size="{radius} {half_length}"
            rgba="{_format_vec(rgba)}"
            condim="6"
            priority="1"
            friction="{_format_vec(friction)}"
            mass="{mass}"/>
    </body>"""


def generate_ellipsoid(size=(0.03, 0.04, 0.02), mass=0.05,
                       pos=(0.015, 0, 0.085), euler=(-1.5708, 0, 0),
                       friction=(0.7, 0.002, 0.002), rgba=(0.3, 0.8, 0.6, 1), is_fixed=False):
    """Generate an ellipsoid geom XML snippet.
    
    MuJoCo ellipsoid size = (x_radius, y_radius, z_radius).
    """
    return f"""
    <!-- Ellipsoid object for grasping -->
    <body name="object" pos="{_format_vec(pos)}" euler="{_format_vec(euler)}">
      {"" if is_fixed else "<freejoint/>"}
      <geom name="grasp_object"
            type="ellipsoid"
            size="{_format_vec(size)}"
            rgba="{_format_vec(rgba)}"
            condim="6"
            priority="1"
            friction="{_format_vec(friction)}"
            mass="{mass}"/>
    </body>"""


def generate_cube(size=0.035, mass=0.05, pos=(0.015, 0, 0.085),
                  euler=(-1.5708, 0, 0), friction=(0.7, 0.002, 0.002),
                  rgba=(0.8, 0.8, 0.3, 1), is_fixed=False):
    """Generate a cube (equal-sided box) geom XML snippet."""
    return generate_box(
        size=(size, size, size), mass=mass, pos=pos,
        euler=euler, friction=friction, rgba=rgba, is_fixed=is_fixed
    )


def generate_pipe(radius=0.018, length=0.12, mass=0.05,
                  pos=(0.015, 0, 0.085), euler=(-1.5708, 0, 0),
                  friction=(0.7, 0.002, 0.002), rgba=(0.6, 0.6, 0.8, 1), is_fixed=False):
    """Generate a pipe (long thin cylinder) geom XML snippet."""
    return generate_cylinder(
        radius=radius, length=length, mass=mass, pos=pos,
        euler=euler, friction=friction, rgba=rgba, is_fixed=is_fixed
    )


def generate_disk(radius=0.04, thickness=0.006, mass=0.05,
                  pos=(0.015, 0, 0.085), euler=(-1.5708, 0, 0),
                  friction=(0.7, 0.002, 0.002), rgba=(0.9, 0.6, 0.6, 1), is_fixed=False):
    """Generate a thin disk (very flat cylinder) geom XML snippet."""
    return generate_cylinder(
        radius=radius, length=thickness, mass=mass, pos=pos,
        euler=euler, friction=friction, rgba=rgba, is_fixed=is_fixed
    )


def generate_block(size=(0.06, 0.04, 0.015), mass=0.05,
                   pos=(0.015, 0, 0.085), euler=(-1.5708, 0, 0),
                   friction=(0.7, 0.002, 0.002), rgba=(0.5, 0.9, 0.7, 1), is_fixed=False):
    """Generate a flat rectangular block geom XML snippet."""
    return generate_box(
        size=size, mass=mass, pos=pos,
        euler=euler, friction=friction, rgba=rgba, is_fixed=is_fixed
    )


def generate_dumbbell(mass=0.05, pos=(0.015, 0, 0.085), euler=(-1.5708, 0, 0),
                      friction=(0.7, 0.002, 0.002), rgba=(0.3, 0.3, 0.3, 1), is_fixed=False):
    """Generate a dumbbell composed of a cylinder handle and two spherical weights."""
    return f"""
    <!-- Dumbbell object for grasping -->
    <body name="object" pos="{_format_vec(pos)}" euler="{_format_vec(euler)}">
      {"" if is_fixed else "<freejoint/>"}
      <geom name="grasp_object" type="cylinder" size="0.015 0.04" rgba="{_format_vec(rgba)}" condim="6" priority="1" friction="{_format_vec(friction)}" mass="{mass*0.2}"/>
      <geom name="weight_left" type="sphere" size="0.035" pos="0 0 -0.04" rgba="{_format_vec(rgba)}" condim="6" priority="1" friction="{_format_vec(friction)}" mass="{mass*0.4}"/>
      <geom name="weight_right" type="sphere" size="0.035" pos="0 0 0.04" rgba="{_format_vec(rgba)}" condim="6" priority="1" friction="{_format_vec(friction)}" mass="{mass*0.4}"/>
    </body>"""

def generate_bottle(mass=0.05, pos=(0.015, 0, 0.085), euler=(-1.5708, 0, 0),
                    friction=(0.7, 0.002, 0.002), rgba=(0.2, 0.6, 0.9, 0.8), is_fixed=False):
    """Generate a bottle composed of a larger body cylinder and a smaller neck cylinder."""
    return f"""
    <!-- Bottle object for grasping -->
    <body name="object" pos="{_format_vec(pos)}" euler="{_format_vec(euler)}">
      {"" if is_fixed else "<freejoint/>"}
      <geom name="grasp_object" type="cylinder" size="0.03 0.05" pos="0 0 -0.02" rgba="{_format_vec(rgba)}" condim="6" priority="1" friction="{_format_vec(friction)}" mass="{mass*0.8}"/>
      <geom name="neck" type="cylinder" size="0.012 0.02" pos="0 0 0.05" rgba="{_format_vec(rgba)}" condim="6" priority="1" friction="{_format_vec(friction)}" mass="{mass*0.2}"/>
    </body>"""

def generate_mug(mass=0.05, pos=(0.015, 0, 0.085), euler=(-1.5708, 0, 0),
                 friction=(0.7, 0.002, 0.002), rgba=(0.8, 0.2, 0.2, 1), is_fixed=False):
    """Generate a mug composed of a cylinder body and a capsule handle."""
    return f"""
    <!-- Mug object for grasping -->
    <body name="object" pos="{_format_vec(pos)}" euler="{_format_vec(euler)}">
      {"" if is_fixed else "<freejoint/>"}
      <geom name="grasp_object" type="cylinder" size="0.035 0.04" rgba="{_format_vec(rgba)}" condim="6" priority="1" friction="{_format_vec(friction)}" mass="{mass*0.8}"/>
      <geom name="handle_vert" type="capsule" size="0.008 0.02" pos="0.045 0 0" rgba="{_format_vec(rgba)}" condim="6" priority="1" friction="{_format_vec(friction)}" mass="{mass*0.1}"/>
      <geom name="handle_top" type="capsule" size="0.008 0.01" pos="0.035 0 0.02" euler="0 1.5708 0" rgba="{_format_vec(rgba)}" condim="6" priority="1" friction="{_format_vec(friction)}" mass="{mass*0.05}"/>
      <geom name="handle_bot" type="capsule" size="0.008 0.01" pos="0.035 0 -0.02" euler="0 1.5708 0" rgba="{_format_vec(rgba)}" condim="6" priority="1" friction="{_format_vec(friction)}" mass="{mass*0.05}"/>
    </body>"""


# ------------------------------------------------------------------ #
#  Master dispatcher                                                  #
# ------------------------------------------------------------------ #

# Map of shape name → (generator function, default kwargs)
SHAPE_REGISTRY = {
    "box":       generate_box,
    "sphere":    generate_sphere,
    "cylinder":  generate_cylinder,
    "capsule":   generate_capsule,
    "ellipsoid": generate_ellipsoid,
    "cube":      generate_cube,
    "pipe":      generate_pipe,
    "disk":      generate_disk,
    "block":     generate_block,
    "dumbbell":  generate_dumbbell,
    "bottle":    generate_bottle,
    "mug":       generate_mug,
}


def get_available_shapes():
    """Return a list of all supported shape names."""
    return list(SHAPE_REGISTRY.keys())


def generate_object_xml(shape, **kwargs):
    """Generate an XML snippet for the requested shape.
    
    Args:
        shape: One of the supported shape names (see get_available_shapes()).
        **kwargs: Any parameter overrides (size, mass, pos, euler, etc.).
    
    Returns:
        XML string for the object body.
    
    Raises:
        ValueError: If the shape name is not recognized.
    """
    shape = shape.lower().strip()
    if shape not in SHAPE_REGISTRY:
        available = ", ".join(get_available_shapes())
        raise ValueError(
            f"Unknown shape '{shape}'. Available shapes: {available}"
        )
    
    generator = SHAPE_REGISTRY[shape]
    return generator(**kwargs)

import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def build_scene(shape="box", **kwargs):
    """Build a complete MuJoCo XML scene with the specified object and hand.
    
    Returns:
        Path to the generated XML file.
    """
    hand_xml_path = os.path.join(
        SCRIPT_DIR, "mujoco_menagerie", "wonik_allegro", "scene_right.xml"
    )
    with open(hand_xml_path, "r") as f:
        xml_content = f.read()
        
    object_xml = generate_object_xml(shape, **kwargs)
    
    # Insert object_xml before </worldbody>
    worldbody_end = xml_content.find("</worldbody>")
    if worldbody_end != -1:
        xml_content = (xml_content[:worldbody_end] + 
                       object_xml + "\n  " + 
                       xml_content[worldbody_end:])
                       
    out_path = os.path.join(SCRIPT_DIR, "current_scene.xml")
    with open(out_path, "w") as f:
        f.write(xml_content)
        
    return out_path

"""
tactile_sensors.py
------------------
Virtual fingertip tactile arrays for the Allegro hand.

The sensor model is intentionally simple and hardware-friendly: object contact
forces on each fingertip are projected into a small 2D taxel grid. This does
not simulate camera-based gel deformation, but it gives an array-shaped tactile
signal similar to pressure-pad hardware.
"""

import numpy as np


FINGERTIP_BODIES = ("ff_tip", "mf_tip", "rf_tip", "th_tip")
FINGER_LABELS = {
    "ff_tip": "Index",
    "mf_tip": "Middle",
    "rf_tip": "Ring",
    "th_tip": "Thumb",
}
FINGER_FILE_LABELS = {
    "ff_tip": "index",
    "mf_tip": "middle",
    "rf_tip": "ring",
    "th_tip": "thumb",
}
FINGER_IMAGE_ORDER = ("rf_tip", "mf_tip", "ff_tip", "th_tip")


def _empty_finger(rows, cols):
    return {
        "values": np.zeros((rows, cols), dtype=float),
        "total_force": 0.0,
        "contact_count": 0,
    }


def _spread_to_grid(grid, row_center, col_center, value, sigma=0.55):
    rows, cols = grid.shape
    row_min = max(0, int(np.floor(row_center - 1)))
    row_max = min(rows - 1, int(np.ceil(row_center + 1)))
    col_min = max(0, int(np.floor(col_center - 1)))
    col_max = min(cols - 1, int(np.ceil(col_center + 1)))

    weights = []
    for row in range(row_min, row_max + 1):
        for col in range(col_min, col_max + 1):
            dist2 = (row - row_center) ** 2 + (col - col_center) ** 2
            weight = float(np.exp(-dist2 / (2.0 * sigma ** 2)))
            weights.append((row, col, weight))

    total_weight = sum(weight for _, _, weight in weights)
    if total_weight <= 0.0:
        return

    for row, col, weight in weights:
        grid[row, col] += value * (weight / total_weight)


def read_taxel_array(
    model,
    data,
    rows=8,
    cols=8,
    patch_width=0.030,
    patch_height=0.030,
    noise_std=0.0,
    rng=None,
):
    """Return a virtual pressure array for each Allegro fingertip.

    Taxel coordinates are approximate fingertip-local x/y coordinates. Contact
    force is distributed over nearby taxels so the output behaves more like a
    soft pressure pad than a single hard contact point.
    """
    import mujoco

    object_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object")
    tactile = {
        "schema_version": "virtual_taxel_array_v1",
        "sensor_model": "simulated_contact_projection",
        "is_simulated": True,
        "rows": int(rows),
        "cols": int(cols),
        "units": "approx_contact_force_N",
        "fingers": {
            name: _empty_finger(rows, cols)
            for name in FINGERTIP_BODIES
        },
    }

    if object_body_id < 0:
        return _finalize(tactile, noise_std, rng)

    tip_body_ids = {}
    for name in FINGERTIP_BODIES:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id >= 0:
            tip_body_ids[body_id] = name

    force = np.zeros(6, dtype=float)
    for contact_index in range(data.ncon):
        contact = data.contact[contact_index]
        body1_id = int(model.geom(contact.geom1).bodyid[0])
        body2_id = int(model.geom(contact.geom2).bodyid[0])

        if body1_id == object_body_id and body2_id in tip_body_ids:
            tip_body_id = body2_id
        elif body2_id == object_body_id and body1_id in tip_body_ids:
            tip_body_id = body1_id
        else:
            continue

        mujoco.mj_contactForce(model, data, contact_index, force)
        normal_force = float(abs(force[0]))
        if normal_force <= 0.0:
            continue

        body_name = tip_body_ids[tip_body_id]
        tip_pos = data.xpos[tip_body_id]
        tip_xmat = data.xmat[tip_body_id].reshape(3, 3)
        local_contact = tip_xmat.T @ (contact.pos - tip_pos)

        u = np.clip((local_contact[0] / patch_width) + 0.5, 0.0, 0.999999)
        v = np.clip((local_contact[1] / patch_height) + 0.5, 0.0, 0.999999)
        col_center = float(u * (cols - 1))
        row_center = float((1.0 - v) * (rows - 1))

        finger = tactile["fingers"][body_name]
        _spread_to_grid(finger["values"], row_center, col_center, normal_force)
        finger["total_force"] += normal_force
        finger["contact_count"] += 1

    return _finalize(tactile, noise_std, rng)


def _finalize(tactile, noise_std, rng):
    if rng is None:
        rng = np.random.default_rng()

    total_force = 0.0
    active_taxels = 0
    for finger in tactile["fingers"].values():
        values = finger["values"]
        if noise_std > 0.0:
            values = values + rng.normal(0.0, noise_std, size=values.shape)
            values = np.clip(values, 0.0, None)
        total_force += float(np.sum(values))
        active_taxels += int(np.count_nonzero(values > 0.0))
        finger["values"] = values.tolist()
        finger["total_force"] = float(finger["total_force"])
        finger["contact_count"] = int(finger["contact_count"])

    tactile["total_force"] = float(total_force)
    tactile["active_taxels"] = int(active_taxels)
    return tactile


def tactile_to_image(tactile, cell_size=28, gap=18, padding=18):
    """Render tactile arrays as a labeled fingertip heatmap image."""
    from PIL import Image, ImageDraw, ImageFont

    if tactile is None:
        return None

    fingers = tactile.get("fingers", {})
    rows = int(tactile.get("rows", 0))
    cols = int(tactile.get("cols", 0))
    if rows <= 0 or cols <= 0:
        return None

    grid_w = cols * cell_size
    grid_h = rows * cell_size
    label_h = 22
    footer_h = 18
    panel_w = grid_w
    panel_h = label_h + grid_h
    width = padding * 2 + panel_w * 4 + gap * 3
    height = padding * 2 + panel_h + footer_h

    image = Image.new("RGB", (width, height), (248, 249, 251))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 13)
        small_font = ImageFont.truetype("arial.ttf", 11)
    except OSError:
        font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    scale = max(_max_taxel_value(tactile), 1e-9)

    layout = {
        "rf_tip": (0, 0),
        "mf_tip": (1, 0),
        "ff_tip": (2, 0),
        "th_tip": (3, 0),
    }

    for finger_name, (layout_col, layout_row) in layout.items():
        x0 = padding + layout_col * (panel_w + gap)
        y0 = padding + layout_row * (panel_h + gap)
        values = _finger_values(tactile, finger_name)

        label = FINGER_LABELS.get(finger_name, finger_name)
        total_force = float(fingers.get(finger_name, {}).get("total_force", 0.0))
        draw.text((x0, y0), f"{label}  {total_force:.2f} N", fill=(34, 38, 46), font=font)

        grid_y = y0 + label_h
        for row in range(rows):
            for col in range(cols):
                value = float(values[row, col])
                color = _heat_color(value / scale)
                x = x0 + col * cell_size
                y = grid_y + row * cell_size
                draw.rectangle(
                    (x, y, x + cell_size - 1, y + cell_size - 1),
                    fill=color,
                    outline=(221, 226, 235),
                )

        if total_force <= 0.0:
            draw.text(
                (x0 + 6, grid_y + grid_h // 2 - 6),
                "no contact",
                fill=(99, 110, 125),
                font=small_font,
            )

    draw.text(
        (padding, height - padding - 2),
        f"active taxels: {tactile.get('active_taxels', 0)}",
        fill=(99, 110, 125),
        font=small_font,
    )
    return image


def save_tactile_image(tactile, filepath, cell_size=28):
    """Save a tactile heatmap PNG and return the file path."""
    image = tactile_to_image(tactile, cell_size=cell_size)
    if image is None:
        return None
    image.save(filepath)
    return filepath


def tactile_finger_to_image(tactile, finger_name, cell_size=28, scale=None):
    """Render one fingertip array as a label-free heatmap image."""
    from PIL import Image, ImageDraw

    if tactile is None:
        return None

    rows = int(tactile.get("rows", 0))
    cols = int(tactile.get("cols", 0))
    if rows <= 0 or cols <= 0:
        return None

    values = _finger_values(tactile, finger_name)
    if scale is None:
        scale = _max_taxel_value(tactile)
    scale = max(float(scale), 1e-9)

    image = Image.new("RGB", (cols * cell_size, rows * cell_size), (248, 249, 251))
    draw = ImageDraw.Draw(image)
    for row in range(rows):
        for col in range(cols):
            value = float(values[row, col])
            color = _heat_color(value / scale)
            x = col * cell_size
            y = row * cell_size
            draw.rectangle(
                (x, y, x + cell_size - 1, y + cell_size - 1),
                fill=color,
                outline=(221, 226, 235),
            )
    return image


def save_tactile_finger_images(tactile, output_dir, filename_prefix, cell_size=28):
    """Save one label-free PNG per fingertip and return a path dict."""
    import os

    if tactile is None:
        return {}

    os.makedirs(output_dir, exist_ok=True)
    paths = {}
    scale = _max_taxel_value(tactile)
    for finger_name in FINGER_IMAGE_ORDER:
        image = tactile_finger_to_image(
            tactile, finger_name, cell_size=cell_size, scale=scale
        )
        if image is None:
            continue
        label = FINGER_FILE_LABELS.get(finger_name, finger_name)
        filepath = os.path.abspath(
            os.path.join(output_dir, f"{filename_prefix}_{label}.png")
        )
        image.save(filepath)
        paths[label] = filepath
    return paths


def _finger_values(tactile, finger_name):
    rows = int(tactile.get("rows", 0))
    cols = int(tactile.get("cols", 0))
    values = np.asarray(
        tactile.get("fingers", {})
        .get(finger_name, {})
        .get("values", np.zeros((rows, cols))),
        dtype=float,
    )
    if values.shape != (rows, cols):
        return np.zeros((rows, cols), dtype=float)
    return values


def _max_taxel_value(tactile):
    max_value = 0.0
    for finger in tactile.get("fingers", {}).values():
        values = np.asarray(finger.get("values", []), dtype=float)
        if values.size:
            max_value = max(max_value, float(np.max(values)))
    return max_value


def _heat_color(value):
    value = float(np.clip(value, 0.0, 1.0))
    stops = [
        (0.00, (238, 242, 247)),
        (0.20, (155, 202, 225)),
        (0.45, (88, 154, 219)),
        (0.70, (246, 190, 92)),
        (1.00, (221, 79, 67)),
    ]
    for index in range(len(stops) - 1):
        left_pos, left_color = stops[index]
        right_pos, right_color = stops[index + 1]
        if value <= right_pos:
            t = (value - left_pos) / max(right_pos - left_pos, 1e-9)
            return tuple(
                int(left_color[channel] + t * (right_color[channel] - left_color[channel]))
                for channel in range(3)
            )
    return stops[-1][1]

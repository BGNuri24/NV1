"""Render the dashboard's smoked glass against its own lighting field."""

from functools import lru_cache

import numpy as np
from PIL import Image


def _lighting(x, y):
    """Diffuse upper light and a darker band above a low reflected light."""
    upper = np.exp(-((x - 0.32) / 0.52) ** 2 - ((y + 0.14) / 0.58) ** 2)
    lower = np.exp(-((x - 0.77) / 0.44) ** 2 - ((y - 1.08) / 0.26) ** 2)
    return 0.82 * upper + 0.43 * lower


@lru_cache(maxsize=8)
def voice_backdrop(width: int, height: int, base: str) -> Image.Image:
    """Show the diffuse light around the microphone as it blends into the panel."""
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    strength = np.sin(np.pi * x) ** 2 * np.sin(np.pi * y) ** 2
    focus = np.exp(-((x - 0.45) / 0.49) ** 2 - ((y - 0.41) / 0.50) ** 2)
    glow = (strength * (0.14 * _lighting(x, y) + 0.063 * focus))[:, :, None]
    tint = np.array(tuple(bytes.fromhex(base[1:])), dtype=np.float32)
    return Image.fromarray(np.round(tint + glow * (235 - tint)).astype(np.uint8))


@lru_cache(maxsize=32)
def glass_surface(width: int, height: int, radius: int, base: str) -> Image.Image:
    """Bend the backdrop through a rounded bevel and composite it into dark glass."""
    x = np.arange(width, dtype=np.float32)[None, :] + 0.5
    y = np.arange(height, dtype=np.float32)[:, None] + 0.5
    dx = x - width / 2
    dy = y - height / 2
    qx = np.abs(dx) - (width / 2 - radius)
    qy = np.abs(dy) - (height / 2 - radius)
    corner_x = np.maximum(qx, 0)
    corner_y = np.maximum(qy, 0)
    corner_distance = np.hypot(corner_x, corner_y)
    edge_distance = radius - corner_distance - np.minimum(np.maximum(qx, qy), 0)
    # Edge normals describe the curved bevel. Refraction falls away toward the center.
    scale = np.maximum(corner_distance, 0.001)
    normal_x = corner_x / scale * np.sign(dx)
    normal_y = corner_y / scale * np.sign(dy)
    inside = np.maximum(edge_distance, 0)
    bend = min(radius, 21) * np.exp(-inside / 6.5)
    light = _lighting((x - bend * normal_x) / width, (y - bend * normal_y) / height)

    upper_edge = np.maximum(-normal_y, 0)
    lower_edge = np.maximum(normal_y, 0)
    highlight = np.exp(-((x / width - 0.32) / 0.49) ** 2)
    reflection = (0.085 + 0.33 * upper_edge * highlight + 0.16 * lower_edge * (1 - highlight))
    rim = np.exp(-((edge_distance - 1.0) / 1.12) ** 2) * reflection
    # Keep the flat face at the same tint as the native fields laid over it.
    curved_edge = np.maximum(0, 1 - inside / 12) ** 2
    bevel = curved_edge * (0.036 + 0.18 * light + 0.11 * upper_edge * highlight + 0.052 * lower_edge)
    glow = np.clip(rim + bevel, 0, 0.64)

    tint = np.array(tuple(bytes.fromhex(base[1:])), dtype=np.float32)
    rgb = tint + glow[:, :, None] * (235 - tint)
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.round(rgb).astype(np.uint8)
    rgba[:, :, 3] = np.round(255 * np.clip(edge_distance + 0.55, 0, 1)).astype(np.uint8)
    return Image.fromarray(rgba)

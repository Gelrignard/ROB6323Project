"""Signed Euclidean margin of a point against the loaded ground-contact hull."""

import numpy as np

from sim_env.gait import _convex_hull


def signed_margin(points, xcom):
    """Distance in metres to the loaded support hull, positive inside and negative outside."""
    # Coordinate rounding matches the shared PPO margin implementation.
    unique = np.unique(np.round(points, 6), axis=0)
    if len(unique) == 0:
        return np.nan, 0
    if len(unique) == 1:
        return -float(np.linalg.norm(xcom - unique[0])), 1
    hull = _convex_hull(unique) if len(unique) > 2 else unique
    edges = np.roll(hull, -1, axis=0) - hull
    offsets = xcom - hull
    along = np.clip(np.sum(offsets * edges, axis=1) / np.sum(edges**2, axis=1), 0, 1)
    distance = float(np.min(np.linalg.norm(offsets - along[:, None] * edges, axis=1)))
    inside = len(hull) >= 3 and np.all(edges[:, 0] * offsets[:, 1] >= edges[:, 1] * offsets[:, 0])
    return distance if inside else -distance, len(hull)

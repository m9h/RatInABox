"""JAX-native environment geometry functions for RatInABox hot path.

Pure functions operating on EnvironmentParams. Environment.__init__ stays
OOP/numpy — these replace only the per-step geometry computations.

All functions are JIT-compatible and vmap-friendly.
"""

import jax
import jax.numpy as jnp

from ratinabox.jax_types import EnvironmentParams
from ratinabox import jax_utils


# ---------------------------------------------------------------------------
# Core vector/distance functions (accounting for environment)
# ---------------------------------------------------------------------------

def env_get_vectors(params, pos1, pos2, line_segments=None):
    """Pairwise vectors from pos2 to pos1, accounting for boundary conditions.

    Replaces Environment.get_vectors_between___accounting_for_environment.

    For periodic BCs: if |vector| > scale/2 in any dimension,
    wraps around (takes shorter periodic path).

    Args:
        params: EnvironmentParams
        pos1: (N, D) positions
        pos2: (M, D) positions
        line_segments: optional precomputed (N, M, 2, D)

    Returns:
        (N, M, D) vectors
    """
    vectors = jax_utils.get_vectors_between(pos1=pos1, pos2=pos2, line_segments=line_segments)

    # Periodic correction (Python-level dispatch — boundary_conditions is static)
    if params.boundary_conditions == "periodic":
        flip = jnp.abs(vectors) > (params.scale / 2)
        vectors = jnp.where(
            flip,
            -jnp.sign(vectors) * (params.scale - jnp.abs(vectors)),
            vectors,
        )
    return vectors


def env_get_distances(params, pos1, pos2, wall_geometry="euclidean"):
    """Pairwise distances accounting for walls and boundaries.

    Replaces Environment.get_distances_between___accounting_for_environment.

    Note: jax.grad only works with wall_geometry="euclidean".
    Line-of-sight uses discrete boolean masking (zero gradients).

    Args:
        params: EnvironmentParams
        pos1: (N, D) positions
        pos2: (M, D) positions
        wall_geometry: "euclidean" or "line_of_sight"

    Returns:
        (N, M) distances
    """
    line_segments = jax_utils.get_line_segments_between(pos1, pos2)
    vectors = env_get_vectors(params, pos1, pos2, line_segments=line_segments)
    distances = jax_utils.get_distances_between(vectors=vectors)

    if wall_geometry == "euclidean":
        return distances

    if wall_geometry == "line_of_sight":
        # Internal walls only (skip boundary walls)
        internal_walls = params.walls[params.n_boundary_walls:]
        n_internal = internal_walls.shape[0]

        # Check if any internal wall obstructs line of sight
        flat_segments = line_segments.reshape(-1, 2, params.D)
        obstructed = jax_utils.vector_intercepts(
            flat_segments, internal_walls, return_collisions=True
        )  # (N*M, n_internal)
        obstructed = obstructed.sum(axis=-1) > 0  # any wall blocks
        obstructed = obstructed.reshape(distances.shape)

        return jnp.where(obstructed, 1000.0, distances)

    raise ValueError(f"Unsupported wall_geometry for JAX: {wall_geometry}. "
                     "Use 'euclidean' or 'line_of_sight'. "
                     "Geodesic requires numpy path.")


def check_wall_collisions(walls, proposed_step):
    """Check if a proposed step collides with any walls.

    Args:
        walls: (N_walls, 2, 2) wall segments
        proposed_step: (2, 2) [prev_pos, new_pos] as a single line segment

    Returns:
        collisions: (N_walls,) boolean array
    """
    step = proposed_step.reshape(1, 2, 2)
    return jax_utils.vector_intercepts(walls, step, return_collisions=True).reshape(-1)


def vectors_from_walls(walls, pos):
    """Shortest vectors from all walls to a position.

    Args:
        walls: (N_walls, 2, 2) wall segments
        pos: (2,) position

    Returns:
        (N_walls, 2) vectors from closest point on each wall to pos
    """
    return jax_utils.shortest_vectors_from_points_to_lines(
        pos.reshape(1, 2), walls
    )[0]  # (N_walls, 2)


# ---------------------------------------------------------------------------
# Boundary conditions
# ---------------------------------------------------------------------------

def apply_boundary_conditions_rectangular(params, pos):
    """Apply boundary conditions for rectangular environments.

    Replaces Environment.apply_boundary_conditions for rectangular case.

    Args:
        params: EnvironmentParams (must have is_rectangular=True)
        pos: (D,) position

    Returns:
        (D,) corrected position
    """
    extent = params.extent  # [left, right, bottom, top]
    margin = 0.01

    if params.boundary_conditions == "periodic":
        px = pos[0] % extent[1]
        py = pos[1] % extent[3]
        return jnp.array([px, py])
    else:
        px = jnp.clip(pos[0], extent[0] + margin, extent[1] - margin)
        py = jnp.clip(pos[1], extent[2] + margin, extent[3] - margin)
        return jnp.array([px, py])


def check_in_rectangular_env(params, pos):
    """Check if position is inside rectangular environment.

    Args:
        params: EnvironmentParams
        pos: (2,) position

    Returns:
        bool
    """
    extent = params.extent
    return (
        (pos[0] > extent[0]) & (pos[0] < extent[1])
        & (pos[1] > extent[2]) & (pos[1] < extent[3])
    )


def point_in_polygon(point, vertices):
    """Ray-casting point-in-polygon test (JAX-native).

    Replaces shapely.Polygon.contains() on the hot path.

    Casts a ray from point in +x direction and counts edge crossings.
    Odd crossings = inside.

    Args:
        point: (2,) point to test
        vertices: (N, 2) ordered polygon vertices

    Returns:
        bool: True if point is inside polygon
    """
    n = vertices.shape[0]
    x, y = point[0], point[1]

    # Edges: vertex[i] -> vertex[(i+1) % n]
    v1 = vertices
    v2 = jnp.roll(vertices, -1, axis=0)

    # For each edge, check if ray crosses
    x1, y1 = v1[:, 0], v1[:, 1]
    x2, y2 = v2[:, 0], v2[:, 1]

    # Edge crosses the horizontal ray if one vertex is above and one below
    cond1 = (y1 > y) != (y2 > y)

    # X coordinate of intersection
    eps = 1e-12
    x_intersect = x1 + (y - y1) * (x2 - x1) / (y2 - y1 + eps)
    cond2 = x < x_intersect

    crossings = jnp.sum(cond1 & cond2)
    return crossings % 2 == 1


def apply_boundary_conditions_1d(params, pos):
    """Apply boundary conditions for 1D environments.

    Args:
        params: EnvironmentParams
        pos: (1,) position

    Returns:
        (1,) corrected position
    """
    extent = params.extent  # [left, right, 0, 0] for 1D
    margin = 0.01

    if params.boundary_conditions == "periodic":
        return jnp.array([pos[0] % extent[1]])
    else:
        return jnp.array([jnp.clip(pos[0], extent[0] + margin, extent[1] - margin)])

"""State pytree NamedTuples for JAX-native RatInABox simulation.

These NamedTuples serve as the core data structures for the functional
JAX backend. They separate into:

- *Params (static geometry/config) — passed as static_argnums, not traced
- *State (dynamic per-step data) — the core pytrees for jit/vmap

Design follows ALF's approach: OOP init stays numpy, hot path uses
pure functions on explicit state pytrees.

References:
    ALF GenerativeModel pattern: alf/generative_model.py
    PGMax pytree patterns: pgmax/factor/factor.py
"""

from typing import NamedTuple

import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class EnvironmentParams(NamedTuple):
    """Static geometry — treat as static_argnums in jit, not traced.

    Extracted from Environment via Environment.to_jax_params().
    """
    D: int                          # 1 or 2
    boundary_conditions: str        # "solid" or "periodic"
    walls: jnp.ndarray              # (N_walls, 2, 2) wall segments
    extent: jnp.ndarray             # (4,) [left, right, bottom, top]
    centre: jnp.ndarray             # (D,)
    scale: float
    is_rectangular: bool
    boundary_vertices: jnp.ndarray  # (N_verts, 2) ordered polygon vertices
    n_boundary_walls: int           # number of boundary walls (first N in walls)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class AgentState(NamedTuple):
    """Dynamic agent state — the core pytree for jit/vmap.

    Updated each step by agent_step(). All fields are JAX arrays.
    """
    t: jnp.ndarray                  # () scalar time
    pos: jnp.ndarray                # (D,) position
    velocity: jnp.ndarray           # (D,) velocity used for dynamics
    head_direction: jnp.ndarray     # (D,) unit vector
    rotational_velocity: jnp.ndarray  # () scalar (2D only, 0 in 1D)
    distance_travelled: jnp.ndarray  # () scalar cumulative
    prev_pos: jnp.ndarray           # (D,) previous position
    measured_velocity: jnp.ndarray  # (D,) actual velocity taken
    prev_measured_velocity: jnp.ndarray  # (D,) for rotational velocity calc
    speed: jnp.ndarray              # () scalar current speed (2D: Rayleigh normal variable)


class AgentParams(NamedTuple):
    """Static agent config — not traced through."""
    dt: float
    speed_mean: float
    speed_std: float
    speed_coherence_time: float
    rotational_velocity_std: float
    rotational_velocity_coherence_time: float
    thigmotaxis: float
    wall_repel_distance: float
    wall_repel_strength: float
    head_direction_smoothing_timescale: float


# ---------------------------------------------------------------------------
# Neurons — shared
# ---------------------------------------------------------------------------

class NeuronsState(NamedTuple):
    """Dynamic neuron state — updated each step."""
    firingrate: jnp.ndarray         # (n,)
    noise: jnp.ndarray              # (n,)


class NeuronsParams(NamedTuple):
    """Shared neuron parameters."""
    noise_std: float
    noise_coherence_time: float
    min_fr: float
    max_fr: float


# ---------------------------------------------------------------------------
# PlaceCells
# ---------------------------------------------------------------------------

class PlaceCellParams(NamedTuple):
    """Static PlaceCell parameters."""
    centres: jnp.ndarray            # (n, D) place field centres
    widths: jnp.ndarray             # (n,) place field widths
    wall_geometry: str              # "euclidean", "line_of_sight", "geodesic"
    description: str                # "gaussian", "diff_of_gaussians", etc.
    min_fr: float
    max_fr: float


# ---------------------------------------------------------------------------
# GridCells
# ---------------------------------------------------------------------------

class GridCellParams(NamedTuple):
    """Static GridCell parameters."""
    gridscales: jnp.ndarray         # (n,)
    phase_offsets: jnp.ndarray      # (n, D) or (n,) for 1D
    w: jnp.ndarray                  # (n, 3, 2) cosine direction vectors (2D only)
    width_ratio: float              # grid field width ratio
    description: str                # "rectified_cosines" or "shifted_cosines"
    min_fr: float
    max_fr: float


# ---------------------------------------------------------------------------
# HeadDirectionCells
# ---------------------------------------------------------------------------

class HeadDirectionCellParams(NamedTuple):
    """Static HeadDirectionCell parameters."""
    preferred_angles: jnp.ndarray   # (n,) preferred directions
    angular_tunings: jnp.ndarray    # (n,) tuning widths (sigma)
    min_fr: float
    max_fr: float


# ---------------------------------------------------------------------------
# BoundaryVectorCells
# ---------------------------------------------------------------------------

class BoundaryVectorCellParams(NamedTuple):
    """Static BVC parameters."""
    tuning_angles: jnp.ndarray      # (n,)
    tuning_distances: jnp.ndarray   # (n,)
    sigma_angles: jnp.ndarray       # (n,)
    sigma_distances: jnp.ndarray    # (n,)
    test_angles: jnp.ndarray        # (N_test,)
    test_directions: jnp.ndarray    # (N_test, 2)
    cell_fr_norm: jnp.ndarray       # (n,) normalization constants
    reference_frame: str            # "allocentric" or "egocentric"
    min_fr: float
    max_fr: float


# ---------------------------------------------------------------------------
# VelocityCells / SpeedCell
# ---------------------------------------------------------------------------

class VelocityCellParams(NamedTuple):
    """Static VelocityCell parameters (extends HeadDirectionCellParams)."""
    preferred_angles: jnp.ndarray   # (n,)
    angular_tunings: jnp.ndarray    # (n,)
    one_sigma_speed: float
    min_fr: float
    max_fr: float


class SpeedCellParams(NamedTuple):
    """Static SpeedCell parameters."""
    one_sigma_speed: float
    min_fr: float
    max_fr: float


# ---------------------------------------------------------------------------
# FeedForwardLayer
# ---------------------------------------------------------------------------

class FeedForwardLayerParams(NamedTuple):
    """Static FeedForwardLayer parameters."""
    weights: tuple                  # tuple of (n_out, n_in) arrays per input
    biases: jnp.ndarray             # (n,)
    activation: str                 # "relu", "sigmoid", "tanh", "linear"
    activation_args: dict           # extra args for activation

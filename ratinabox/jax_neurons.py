"""Differentiable firing rate functions for RatInABox neuron types.

The core jax.grad target. Each function computes firing rates as a
pure function of position/velocity and neuron parameters.

Key design choice: no deriv parameter on activation — use jax.grad
directly to get gradients through the full computation graph.

Gradient limitation: jax.grad works with wall_geometry="euclidean" only.
Line-of-sight wall geometry uses discrete boolean ops with zero gradients.

Usage:
    >>> import jax
    >>> from ratinabox.jax_neurons import place_cells_get_state
    >>>
    >>> # Forward pass
    >>> fr = place_cells_get_state(pc_params, env_params, pos)
    >>>
    >>> # Gradient of total firing w.r.t. position
    >>> grad_fn = jax.grad(lambda p: place_cells_get_state(
    ...     pc_params, env_params, p).sum())
    >>> grad = grad_fn(pos)
"""

import jax
import jax.numpy as jnp

from ratinabox.jax_types import (
    EnvironmentParams, AgentState, NeuronsState, NeuronsParams,
    PlaceCellParams, GridCellParams, HeadDirectionCellParams,
    BoundaryVectorCellParams, VelocityCellParams, SpeedCellParams,
)
from ratinabox import jax_utils
from ratinabox import jax_environment as jenv


# ---------------------------------------------------------------------------
# PlaceCells
# ---------------------------------------------------------------------------

def place_cells_get_state(params, env_params, pos):
    """Compute place cell firing rates.

    Gaussian (or variant) basis functions centred on place field locations.

    Args:
        params: PlaceCellParams
        env_params: EnvironmentParams
        pos: (D,) or (N_pos, D) agent position(s)

    Returns:
        (n,) or (n, N_pos) firing rates
    """
    pos = jnp.atleast_2d(pos)

    # Distances from each place cell centre to each position
    dist = jenv.env_get_distances(
        env_params, params.centres, pos, wall_geometry=params.wall_geometry
    )  # (n, N_pos)

    widths = params.widths[:, None]  # (n, 1) for broadcasting

    # Compute firing rate based on description
    if params.description == "gaussian":
        fr = jnp.exp(-(dist ** 2) / (2.0 * widths ** 2))
    elif params.description == "gaussian_threshold":
        raw = jnp.exp(-(dist ** 2) / (2.0 * widths ** 2))
        threshold = jnp.exp(-0.5)
        fr = jnp.maximum(raw - threshold, 0.0) / (1.0 - threshold)
    elif params.description == "diff_of_gaussians":
        ratio = 1.5
        g1 = jnp.exp(-(dist ** 2) / (2.0 * widths ** 2))
        g2 = (1.0 / ratio ** 2) * jnp.exp(-(dist ** 2) / (2.0 * (ratio * widths) ** 2))
        fr = (g1 - g2) * ratio ** 2 / (ratio ** 2 - 1.0)
    elif params.description == "one_hot":
        closest = jnp.argmin(jnp.abs(dist), axis=0)  # (N_pos,)
        fr = jnp.eye(params.centres.shape[0])[closest].T  # (n, N_pos)
    elif params.description == "top_hat":
        fr = (dist < widths).astype(jnp.float32)
    else:
        fr = jnp.exp(-(dist ** 2) / (2.0 * widths ** 2))  # default gaussian

    fr = fr * (params.max_fr - params.min_fr) + params.min_fr
    return fr


# ---------------------------------------------------------------------------
# GridCells
# ---------------------------------------------------------------------------

def grid_cells_get_state_2d(params, pos):
    """Compute 2D grid cell firing rates.

    Three cosines at 60-degree offsets, rectified or shifted.

    Args:
        params: GridCellParams
        pos: (N_pos, 2) positions

    Returns:
        (n, N_pos) firing rates
    """
    pos = jnp.atleast_2d(pos)
    n_cells = params.gridscales.shape[0]
    n_pos = pos.shape[0]

    # Phase offsets as spatial origins
    origin = params.gridscales[:, None] * params.phase_offsets / (2 * jnp.pi)  # (n, 2)
    vecs = jax_utils.get_vectors_between(origin, pos)  # (n, N_pos, 2)

    # Three cosine direction vectors
    w1 = params.w[:, 0, :][:, None, :]  # (n, 1, 2)
    w2 = params.w[:, 1, :][:, None, :]
    w3 = params.w[:, 2, :][:, None, :]
    gs = params.gridscales[:, None]  # (n, 1)

    phi_1 = (2.0 * jnp.pi / gs) * (vecs * w1).sum(axis=-1)
    phi_2 = (2.0 * jnp.pi / gs) * (vecs * w2).sum(axis=-1)
    phi_3 = (2.0 * jnp.pi / gs) * (vecs * w3).sum(axis=-1)

    raw = (1.0 / 3.0) * (jnp.cos(phi_1) + jnp.cos(phi_2) + jnp.cos(phi_3))

    if params.description == "rectified_cosines":
        wr = params.width_ratio
        fr_at_fw = (1.0 / 3.0) * (2.0 * jnp.cos(jnp.sqrt(3.0) * jnp.pi * wr / 2.0) + 1.0)
        fr = (raw - fr_at_fw) / (1.0 - fr_at_fw)
        fr = jnp.maximum(fr, 0.0)
    elif params.description == "shifted_cosines":
        fr = (2.0 / 3.0) * (raw + 0.5)
    else:
        fr = jnp.maximum(raw, 0.0)

    return fr * (params.max_fr - params.min_fr) + params.min_fr


def grid_cells_get_state_1d(params, pos):
    """Compute 1D grid cell firing rates.

    Args:
        params: GridCellParams
        pos: (N_pos, 1) positions

    Returns:
        (n, N_pos) firing rates
    """
    pos = jnp.atleast_2d(pos)  # (N_pos, 1)

    raw = jnp.cos(
        (2.0 * jnp.pi / params.gridscales[:, None]) * pos.T
        - params.phase_offsets[:, None]
    )  # (n, N_pos)

    if params.description.endswith("rectified_cosines"):
        fr_at_fw = jnp.cos(params.width_ratio * jnp.pi)
        fr = (raw - fr_at_fw) / (1.0 - fr_at_fw)
        fr = jnp.maximum(fr, 0.0)
    elif params.description.endswith("shifted_cosines"):
        fr = 0.5 * (raw + 1.0)
    else:
        fr = jnp.maximum(raw, 0.0)

    return fr * (params.max_fr - params.min_fr) + params.min_fr


# ---------------------------------------------------------------------------
# HeadDirectionCells
# ---------------------------------------------------------------------------

def head_direction_cells_get_state_2d(params, head_direction):
    """Compute 2D head direction cell firing rates via von Mises tuning.

    Args:
        params: HeadDirectionCellParams
        head_direction: (2,) unit vector

    Returns:
        (n,) firing rates
    """
    angle = jax_utils.get_angle(head_direction)
    fr = jax_utils.von_mises(angle, params.preferred_angles, params.angular_tunings, norm=1.0)
    return fr * (params.max_fr - params.min_fr) + params.min_fr


def head_direction_cells_get_state_1d(head_direction):
    """Compute 1D head direction cell firing rates.

    Returns [left_fr, right_fr] based on direction sign.

    Args:
        head_direction: (1,) direction

    Returns:
        (2,) firing rates
    """
    sign = jnp.sign(head_direction[0])
    return jnp.array([jnp.maximum(0.0, sign), jnp.maximum(0.0, -sign)])


# ---------------------------------------------------------------------------
# VelocityCells
# ---------------------------------------------------------------------------

def velocity_cells_get_state(params, velocity):
    """Compute velocity cell firing rates.

    HD cell tuning scaled by speed.

    Args:
        params: VelocityCellParams
        velocity: (2,) velocity vector

    Returns:
        (n,) firing rates
    """
    direction = velocity / jnp.maximum(jnp.linalg.norm(velocity), 1e-8)
    angle = jax_utils.get_angle(direction)
    hd_fr = jax_utils.von_mises(angle, params.preferred_angles, params.angular_tunings, norm=1.0)
    speed_scale = jnp.linalg.norm(velocity) / params.one_sigma_speed
    fr = hd_fr * speed_scale
    return fr * (params.max_fr - params.min_fr) + params.min_fr


# ---------------------------------------------------------------------------
# SpeedCell
# ---------------------------------------------------------------------------

def speed_cell_get_state(params, velocity):
    """Compute speed cell firing rate (single neuron).

    Args:
        params: SpeedCellParams
        velocity: (D,) velocity vector

    Returns:
        (1,) firing rate
    """
    speed = jnp.linalg.norm(velocity)
    fr = jnp.array([speed / params.one_sigma_speed])
    return fr * (params.max_fr - params.min_fr) + params.min_fr


# ---------------------------------------------------------------------------
# BoundaryVectorCells
# ---------------------------------------------------------------------------

def boundary_vector_cells_get_state(params, env_params, pos, head_direction=None):
    """Compute BVC firing rates.

    Casts test rays in all directions, finds wall intersections,
    and applies gaussian x von_mises tuning.

    This is the most expensive neuron type: O(N_cells x N_test x N_walls).
    JAX XLA + GPU parallelism helps significantly.

    Args:
        params: BoundaryVectorCellParams
        env_params: EnvironmentParams
        pos: (2,) position
        head_direction: optional (2,) for egocentric reference frame

    Returns:
        (n,) firing rates
    """
    pos = pos.reshape(1, 2)  # (1, 2)
    n_cells = params.tuning_angles.shape[0]
    n_test = params.test_angles.shape[0]
    walls = env_params.walls
    n_walls = walls.shape[0]

    # Build test line segments from position in each direction
    # pos_segments: (N_test, 2, 2) = [[pos, pos + test_dir], ...]
    pos_tiled = jnp.broadcast_to(pos, (n_test, 2))  # (N_test, 2)
    endpoints = pos_tiled + params.test_directions  # (N_test, 2)
    pos_segments = jnp.stack([pos_tiled, endpoints], axis=1)  # (N_test, 2, 2)

    # Find intersections with walls
    intercepts = jax_utils.vector_intercepts(pos_segments, walls)  # (N_test, N_walls, 2)
    dist_to_walls = intercepts[:, :, 0]  # (N_test, N_walls)

    # Find closest wall in each direction (forward only: l_a > 0, l_b in [0,1])
    forward_hit = (intercepts[:, :, 0] > 0) & (intercepts[:, :, 1] >= 0) & (intercepts[:, :, 1] <= 1)
    # Set non-hits to very large distance
    dist_masked = jnp.where(forward_hit, dist_to_walls, 1e6)
    # Closest wall per test direction
    closest_wall_dist = jnp.min(dist_masked, axis=-1)  # (N_test,)

    # Test angles, possibly shifted for egocentric frame
    test_angles = params.test_angles
    if params.reference_frame == "egocentric" and head_direction is not None:
        head_bearing = jax_utils.get_angle(head_direction)
        test_angles = test_angles - head_bearing

    # Compute BVC response: gaussian(distance) x von_mises(angle) summed over directions
    # Shapes: tuning params (n_cells,), test data (n_test,) -> need (n_cells, n_test)
    td = params.tuning_distances[:, None]  # (n_cells, 1)
    sd = params.sigma_distances[:, None]
    ta = params.tuning_angles[:, None]
    sa = params.sigma_angles[:, None]
    d = closest_wall_dist[None, :]  # (1, n_test)
    a = test_angles[None, :]  # (1, n_test)

    g = (jax_utils.gaussian(d, td, sd, norm=1.0)
         * jax_utils.von_mises(a, ta, sa, norm=1.0))  # (n_cells, n_test)

    fr = g.sum(axis=-1)  # (n_cells,)
    fr = fr / params.cell_fr_norm
    return fr * (params.max_fr - params.min_fr) + params.min_fr


# ---------------------------------------------------------------------------
# FeedForward layer
# ---------------------------------------------------------------------------

def feedforward_get_state(weights, biases, input_frs, activation="relu",
                          activation_args=None):
    """Feedforward layer: W @ input + bias, then activation.

    Args:
        weights: tuple of (n_out, n_in) weight matrices (one per input)
        biases: (n_out,) bias vector
        input_frs: tuple of (n_in,) firing rate arrays (one per input)
        activation: activation function name
        activation_args: dict of extra args

    Returns:
        (n_out,) firing rates
    """
    V = biases.copy()
    for w, inp in zip(weights, input_frs):
        V = V + w @ inp
    return jax_utils.activate(V, activation=activation, other_args=activation_args)


# ---------------------------------------------------------------------------
# Neuron update (noise + get_state wrapper)
# ---------------------------------------------------------------------------

def neurons_update(neuron_params, neuron_state, firingrate, rng_key, dt):
    """Update neuron state: add OU noise to firing rate.

    Args:
        neuron_params: NeuronsParams
        neuron_state: NeuronsState (previous noise)
        firingrate: (n,) computed firing rate from get_state
        rng_key: JAX PRNG key
        dt: timestep

    Returns:
        new NeuronsState
    """
    d_noise = jax_utils.ornstein_uhlenbeck(
        dt=dt,
        x=neuron_state.noise,
        drift=jnp.array(0.0),
        noise_scale=jnp.array(neuron_params.noise_std),
        coherence_time=jnp.array(neuron_params.noise_coherence_time),
        rng_key=rng_key,
    )
    noise = neuron_state.noise + d_noise
    return NeuronsState(firingrate=firingrate + noise, noise=noise)

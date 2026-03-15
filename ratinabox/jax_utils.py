"""Pure JAX geometry and math functions for RatInABox hot path.

These are functional ports of the numpy functions from utils.py.
Each function is a pure function (no side effects, no mutation)
suitable for jax.jit and jax.vmap.

Functions that stay in numpy (init/plotting only):
    - distribution_sampler (scipy.stats.truncnorm)
    - interpolate_and_smooth (scipy.ndimage)
    - bin_data_for_histogramming, mountain_plot, save_figure
    - create_*_assembly functions

Scipy replacements:
    scipy.special.i0 -> jax.scipy.special.i0
    scipy.stats.norm.cdf/ppf -> jax.scipy.stats.norm.cdf/ppf
"""

import jax
import jax.numpy as jnp
from functools import partial


# ---------------------------------------------------------------------------
# Geometry functions
# ---------------------------------------------------------------------------

def get_perpendicular(a):
    """Perpendicular of 2D vector(s). Supports batched (..., 2) input.

    Original: b = np.empty_like(a); b[0] = -a[1]; b[1] = a[0]
    JAX port: stack to avoid in-place mutation.
    """
    return jnp.stack([-a[..., 1], a[..., 0]], axis=-1)


def vector_intercepts(vector_list_a, vector_list_b, return_collisions=False):
    """Line segment intersection parameters.

    Args:
        vector_list_a: (N_a, 2, 2) line segments
        vector_list_b: (N_b, 2, 2) line segments
        return_collisions: if True, return boolean collision array

    Returns:
        intercepts: (N_a, N_b, 2) intersection parameters [l_a, l_b]
        or collisions: (N_a, N_b) boolean array if return_collisions=True

    Original used np.random.normal jitter for numerical stability.
    JAX port uses eps on denominators instead (deterministic, JIT-safe).
    """
    vector_list_a = vector_list_a.reshape(-1, 2, 2)
    vector_list_b = vector_list_b.reshape(-1, 2, 2)

    # Direction vectors
    sa = vector_list_a[:, 1, :] - vector_list_a[:, 0, :]  # (N_a, 2)
    sb = vector_list_b[:, 1, :] - vector_list_b[:, 0, :]  # (N_b, 2)

    # Perpendiculars (no mutation)
    sa_p = jnp.stack([-sa[:, 1], sa[:, 0]], axis=1)  # (N_a, 2)
    sb_p = jnp.stack([-sb[:, 1], sb[:, 0]], axis=1)  # (N_b, 2)

    # d0 = p_b_0 - p_a_0
    d0 = (jnp.expand_dims(vector_list_b[:, 0, :], axis=0)
          - jnp.expand_dims(vector_list_a[:, 0, :], axis=1))  # (N_a, N_b, 2)

    # Broadcast for dot products
    sa_exp = jnp.expand_dims(sa, axis=1)      # (N_a, 1, 2)
    sb_exp = jnp.expand_dims(sb, axis=0)      # (1, N_b, 2)
    sa_p_exp = jnp.expand_dims(sa_p, axis=1)  # (N_a, 1, 2)
    sb_p_exp = jnp.expand_dims(sb_p, axis=0)  # (1, N_b, 2)

    # Intersection parameters with safe division (avoids sign-flip near zero)
    denom_a = (sa_exp * sb_p_exp).sum(axis=-1)  # (N_a, N_b)
    denom_b = (sb_exp * sa_p_exp).sum(axis=-1)  # (N_a, N_b)

    safe_denom_a = jnp.where(jnp.abs(denom_a) < 1e-12, 1.0, denom_a)
    safe_denom_b = jnp.where(jnp.abs(denom_b) < 1e-12, 1.0, denom_b)
    l_a = jnp.where(jnp.abs(denom_a) < 1e-12, 1e6,
                     (d0 * sb_p_exp).sum(axis=-1) / safe_denom_a)
    l_b = jnp.where(jnp.abs(denom_b) < 1e-12, 1e6,
                     (-d0 * sa_p_exp).sum(axis=-1) / safe_denom_b)

    intercepts = jnp.stack((l_a, l_b), axis=-1)

    if return_collisions:
        collisions = (
            (intercepts[:, :, 0] > 0)
            & (intercepts[:, :, 0] < 1)
            & (intercepts[:, :, 1] > 0)
            & (intercepts[:, :, 1] < 1)
        )
        return collisions

    return intercepts


def vector_intercepts_both(vector_list_a, vector_list_b):
    """Return both intercepts and collisions (avoids recomputation).

    Replaces return_collisions="as_well" branch.
    """
    intercepts = vector_intercepts(vector_list_a, vector_list_b, return_collisions=False)
    collisions = (
        (intercepts[:, :, 0] > 0)
        & (intercepts[:, :, 0] < 1)
        & (intercepts[:, :, 1] > 0)
        & (intercepts[:, :, 1] < 1)
    )
    return intercepts, collisions


def shortest_vectors_from_points_to_lines(positions, vectors):
    """Shortest vectors FROM line segments TO positions.

    Args:
        positions: (N_p, 2) points
        vectors: (N_v, 2, 2) line segments [start, end]

    Returns:
        perp: (N_p, N_v, 2) shortest vectors

    Original used np.random.normal jitter + in-place l_v clipping.
    JAX port uses jnp.clip (pure).
    """
    positions = positions.reshape(-1, 2)
    vectors = vectors.reshape(-1, 2, 2)

    N_p = positions.shape[0]
    N_v = vectors.shape[0]

    d = jnp.expand_dims(positions, axis=1) - jnp.expand_dims(vectors[:, 0, :], axis=0)  # (N_p, N_v, 2)
    s = vectors[:, 1, :] - vectors[:, 0, :]  # (N_v, 2)

    # Dot product via broadcasting (no need to tile)
    eps = 1e-12
    l_v = (d * s).sum(axis=-1) / ((s * s).sum(axis=-1) + eps)  # (N_p, N_v)

    # Clip instead of in-place mutation
    l_v = jnp.clip(l_v, 0.0, 1.0)

    # Compute perpendicular vectors
    p_p = jnp.expand_dims(positions, axis=1)  # (N_p, 1, 2) -> broadcasts
    p_v_0 = jnp.expand_dims(vectors[:, 0, :], axis=0)  # (1, N_v, 2) -> broadcasts
    l_v_exp = jnp.expand_dims(l_v, axis=-1)  # (N_p, N_v, 1)

    perp = p_p - (p_v_0 + l_v_exp * s)  # (N_p, N_v, 2)

    return perp


def get_line_segments_between(pos1, pos2):
    """Pairwise line segments from pos1 to pos2.

    Args:
        pos1: (N, D) positions
        pos2: (M, D) positions

    Returns:
        (N, M, 2, D) line segments
    """
    pos1_ = pos1.reshape(-1, 1, pos1.shape[-1])
    pos2_ = pos2.reshape(1, -1, pos2.shape[-1])
    pos1_b = jnp.broadcast_to(pos1_, (pos1_.shape[0], pos2_.shape[1], pos1_.shape[2]))
    pos2_b = jnp.broadcast_to(pos2_, (pos1_.shape[0], pos2_.shape[1], pos2_.shape[2]))
    return jnp.stack((pos1_b, pos2_b), axis=-2)


def get_vectors_between(pos1=None, pos2=None, line_segments=None):
    """Pairwise vectors from pos2 to pos1.

    Args:
        pos1: (N, D) positions
        pos2: (M, D) positions
        line_segments: optional precomputed (N, M, 2, D)

    Returns:
        (N, M, D) vectors from pos2 to pos1
    """
    if line_segments is None:
        line_segments = get_line_segments_between(pos1, pos2)
    return line_segments[..., 0, :] - line_segments[..., 1, :]


def get_distances_between(pos1=None, pos2=None, vectors=None):
    """Pairwise euclidean distances.

    Args:
        pos1: (N, D) positions
        pos2: (M, D) positions
        vectors: optional precomputed (N, M, D)

    Returns:
        (N, M) distances
    """
    if vectors is None:
        vectors = get_vectors_between(pos1, pos2)
    # Use sqrt(sum_sq + eps) instead of linalg.norm to avoid NaN gradients at zero
    return jnp.sqrt(jnp.sum(vectors ** 2, axis=-1) + 1e-12)


def get_angle(vector):
    """Angle of 2D vector(s), anticlockwise from x-axis, in [0, 2pi).

    Args:
        vector: (..., 2) direction vector(s)

    Returns:
        (...,) angles in radians
    """
    return jnp.mod(jnp.arctan2(vector[..., 1], vector[..., 0] + 1e-6), 2 * jnp.pi)


def get_bearing(vector):
    """Bearing of 2D vector(s), clockwise from North.

    bearing = (pi/2 - angle) mod 2pi
    """
    return jnp.mod(jnp.pi / 2 - get_angle(vector), 2 * jnp.pi)


def rotate(vector, theta):
    """Rotate 2D vector anticlockwise by theta.

    Args:
        vector: (2,) vector
        theta: scalar angle in radians

    Returns:
        (2,) rotated vector
    """
    c, s = jnp.cos(theta), jnp.sin(theta)
    R = jnp.array([[c, -s], [s, c]])
    return R @ vector


def wall_bounce(current_velocity, wall):
    """Elastic bounce off a wall segment.

    Args:
        current_velocity: (2,) velocity vector
        wall: (2, 2) wall segment [start, end]

    Returns:
        (2,) new velocity after bounce
    """
    wall_dir = wall[1] - wall[0]
    wall_perp = get_perpendicular(wall_dir)

    # Orient perpendicular toward velocity
    wall_perp = jnp.where(
        jnp.dot(wall_perp, current_velocity) > 0,
        wall_perp,
        -wall_perp,
    )
    wall_par = jnp.where(
        jnp.dot(wall_dir, current_velocity) > 0,
        wall_dir,
        -wall_dir,
    )

    # Normalize with zero-length protection
    wall_par = wall_par / jnp.maximum(jnp.linalg.norm(wall_par), 1e-8)
    wall_perp = wall_perp / jnp.maximum(jnp.linalg.norm(wall_perp), 1e-8)

    # Reflect: keep parallel component, flip perpendicular
    return (wall_par * jnp.dot(current_velocity, wall_par)
            - wall_perp * jnp.dot(current_velocity, wall_perp))


def pi_domain(x):
    """Wrap angle to [-pi, pi].

    Original: x_[x_ > np.pi] = -2*pi + x_[x_ > np.pi]
    JAX port: jnp.where (pure).
    """
    x = x % (2 * jnp.pi)
    return jnp.where(x > jnp.pi, x - 2 * jnp.pi, x)


# ---------------------------------------------------------------------------
# Stochastic dynamics
# ---------------------------------------------------------------------------

def ornstein_uhlenbeck(dt, x, drift, noise_scale, coherence_time, rng_key):
    """Ornstein-Uhlenbeck process step (JAX-native).

    Original used np.random.normal (implicit global RNG).
    JAX port takes explicit rng_key.

    Args:
        dt: timestep
        x: current value (scalar or array)
        drift: drift target
        noise_scale: noise magnitude
        coherence_time: decorrelation timescale
        rng_key: JAX PRNG key

    Returns:
        dx: the update to x
    """
    drift = drift * jnp.ones_like(x)
    noise_scale = noise_scale * jnp.ones_like(x)
    coherence_time = coherence_time * jnp.ones_like(x)
    sigma = jnp.sqrt((2 * noise_scale ** 2) / (coherence_time * dt))
    theta = 1.0 / coherence_time
    noise = jax.random.normal(rng_key, shape=x.shape) * dt
    dx = theta * (drift - x) * dt + sigma * noise
    return dx


# ---------------------------------------------------------------------------
# Distribution functions
# ---------------------------------------------------------------------------

def get_rayleigh_sigma(mean):
    """Rayleigh sigma from mean."""
    return mean / jnp.sqrt(jnp.pi / 2)


def get_rayleigh_mean(sigma):
    """Rayleigh mean from sigma."""
    return sigma * jnp.sqrt(jnp.pi / 2)


def normal_to_rayleigh(x, sigma=1.0):
    """Transform standard normal variable to Rayleigh distributed.

    scipy.stats.norm.cdf -> jax.scipy.stats.norm.cdf
    """
    u = jax.scipy.stats.norm.cdf(x)  # normal to uniform
    # Clip to avoid log(0)
    u = jnp.clip(u, 1e-7, 1.0 - 1e-7)
    return sigma * jnp.sqrt(-2.0 * jnp.log(1.0 - u))  # uniform to rayleigh


def rayleigh_to_normal(x, sigma=1.0):
    """Transform Rayleigh variable to standard normal.

    scipy.stats.norm.ppf -> jax.scipy.stats.norm.ppf
    """
    u = 1.0 - jnp.exp(-(x ** 2) / (2.0 * sigma ** 2))  # rayleigh to uniform
    u = jnp.clip(u, 1e-7, 1.0 - 1e-7)
    return jax.scipy.stats.norm.ppf(u)  # uniform to normal


# ---------------------------------------------------------------------------
# Basis functions (neural tuning curves)
# ---------------------------------------------------------------------------

def gaussian(x, mu, sigma, norm=None):
    """Gaussian function, supports broadcasting.

    Args:
        x, mu, sigma: broadcastable arrays
        norm: if provided, sets peak value. Default: proper normalization.

    Returns:
        gaussian(x; mu, sigma)
    """
    g = jnp.exp(-((x - mu) ** 2) / (2.0 * sigma ** 2))
    if norm is None:
        norm = 1.0 / jnp.sqrt(2.0 * jnp.pi * sigma ** 2)
    return g * norm


def von_mises(theta, mu, sigma, norm=None):
    """Von Mises function.

    kappa = 1/sigma^2 (small sigma approximation).
    scipy.special.i0 -> jax.scipy.special.i0

    Args:
        theta, mu, sigma: broadcastable arrays (radians)
        norm: if provided, sets peak value.

    Returns:
        von_mises(theta; mu, sigma)
    """
    kappa = 1.0 / (sigma ** 2)
    # Compute in shifted log-space to avoid overflow: exp(kappa*cos) / exp(kappa)
    # = exp(kappa*(cos - 1)), which is always in (-inf, 0]
    v = jnp.exp(kappa * (jnp.cos(theta - mu) - 1.0))
    if norm is None:
        norm = 1.0 / (2.0 * jnp.pi * jax.scipy.special.i0(kappa))
    return v * norm


# ---------------------------------------------------------------------------
# Activation functions
# ---------------------------------------------------------------------------

def activate(x, activation="sigmoid", other_args=None):
    """Activation function (JAX-native, no deriv support — use jax.grad).

    Simplified vs numpy version: no deriv parameter since jax.grad handles
    derivatives automatically. This is a key design difference.

    Args:
        x: input array
        activation: "linear", "sigmoid", "relu", "tanh", "retanh", "softmax"
        other_args: dict of extra params (gain, threshold, max_fr, etc.)
    """
    if other_args is None:
        other_args = {}

    if activation == "linear":
        return x

    if activation == "sigmoid":
        max_fr = other_args.get("max_fr", 1.0)
        min_fr = other_args.get("min_fr", 0.0)
        mid_x = other_args.get("mid_x", 1.0)
        width_x = other_args.get("width_x", 2.0)
        beta = jnp.log((1.0 - 0.05) / 0.05) / (0.5 * width_x)
        return (max_fr - min_fr) / (1.0 + jnp.exp(-beta * (x - mid_x))) + min_fr

    if activation == "relu":
        gain = other_args.get("gain", 1.0)
        threshold = other_args.get("threshold", 0.0)
        return gain * jnp.maximum(0.0, x - threshold)

    if activation == "tanh":
        gain = other_args.get("gain", 1.0)
        threshold = other_args.get("threshold", 0.0)
        return gain * jnp.tanh(x - threshold)

    if activation == "retanh":
        gain = other_args.get("gain", 1.0)
        threshold = other_args.get("threshold", 0.0)
        return gain * jnp.maximum(0.0, jnp.tanh(x - threshold))

    if activation == "softmax":
        gain = other_args.get("gain", 1.0)
        threshold = other_args.get("threshold", 0.0)
        return gain * jnp.log(1.0 + jnp.exp(x - threshold))

    raise ValueError(f"Unknown activation: {activation}")

"""Functional JAX agent simulation step for RatInABox.

The core jit/vmap target. Converts the mutable Agent.update() method
into a pure function: (state, rng) -> new_state.

Architecture follows ALF's BatchAgent pattern (alf/jax_native.py):
pure functions + explicit state + jax.vmap for batching.

Usage:
    >>> from ratinabox.jax_agent import agent_step, simulate
    >>> import jax
    >>>
    >>> # Single step
    >>> new_state = jax.jit(agent_step, static_argnums=(0,1))(
    ...     env_params, agent_params, state, rng_key)
    >>>
    >>> # Batch over 100 agents
    >>> batch_step = jax.vmap(agent_step, in_axes=(None, None, 0, 0))
    >>> new_states = jax.jit(batch_step, static_argnums=(0,1))(
    ...     env_params, agent_params, batched_states, batched_keys)
    >>>
    >>> # Full trajectory via lax.scan
    >>> trajectory = simulate(env_params, agent_params, init_state, 1000, rng_key)
"""

import jax
import jax.numpy as jnp

from ratinabox.jax_types import EnvironmentParams, AgentParams, AgentState
from ratinabox import jax_utils
from ratinabox import jax_environment as jenv


# ---------------------------------------------------------------------------
# Sub-functions (all pure, no mutation)
# ---------------------------------------------------------------------------

def _stochastic_velocity_update_2d(agent_params, state, rng_key):
    """2D stochastic velocity update via OU process on rotation + speed.

    Returns updated velocity and rotational_velocity and speed normal variable.
    """
    k1, k2 = jax.random.split(rng_key)

    # Update rotational velocity (OU process)
    d_rot = jax_utils.ornstein_uhlenbeck(
        dt=agent_params.dt,
        x=state.rotational_velocity,
        drift=jnp.array(0.0),
        noise_scale=jnp.array(agent_params.rotational_velocity_std),
        coherence_time=jnp.array(agent_params.rotational_velocity_coherence_time),
        rng_key=k1,
    )
    rot_vel = state.rotational_velocity + d_rot

    # Rotate velocity by angular change
    dtheta = rot_vel * agent_params.dt
    velocity = jax_utils.rotate(state.velocity, dtheta)

    # Update speed (Rayleigh-distributed via normal transform)
    speed = jnp.linalg.norm(velocity)
    # Avoid zero speed
    velocity = jnp.where(speed < 1e-8, jnp.array([1e-8, 0.0]), velocity)
    speed = jnp.maximum(speed, 1e-8)

    normal_var = jax_utils.rayleigh_to_normal(speed, sigma=agent_params.speed_mean)
    d_normal = jax_utils.ornstein_uhlenbeck(
        dt=agent_params.dt,
        x=normal_var,
        drift=jnp.array(0.0),
        noise_scale=jnp.array(1.0),
        coherence_time=jnp.array(agent_params.speed_coherence_time),
        rng_key=k2,
    )
    normal_var = normal_var + d_normal

    # If speed_std == 0, use constant speed
    speed_new = jnp.where(
        agent_params.speed_std == 0.0,
        agent_params.speed_mean,
        jax_utils.normal_to_rayleigh(normal_var, sigma=agent_params.speed_mean),
    )

    velocity = (speed_new / speed) * velocity

    return velocity, rot_vel, normal_var


def _stochastic_velocity_update_1d(agent_params, state, rng_key):
    """1D stochastic velocity update via OU process on speed."""
    d_vel = jax_utils.ornstein_uhlenbeck(
        dt=agent_params.dt,
        x=state.velocity,
        drift=jnp.array(agent_params.speed_mean),
        noise_scale=jnp.array(agent_params.speed_std),
        coherence_time=jnp.array(agent_params.speed_coherence_time),
        rng_key=rng_key,
    )
    return state.velocity + d_vel


def _drift_velocity_update(agent_params, velocity, drift_velocity):
    """Deterministic drift toward target velocity.

    No noise (noise_scale=0), so this is a pure exponential approach.
    Uses a dummy rng_key since noise_scale=0 means no randomness.
    """
    # OU with zero noise = deterministic drift
    coherence_time = agent_params.speed_coherence_time
    dt = agent_params.dt
    theta = 1.0 / coherence_time
    dv = theta * (drift_velocity - velocity) * dt
    return velocity + dv


def _wall_velocity_update_2d(env_params, agent_params, pos, velocity):
    """Wall repulsion via spring + conveyor belt model (2D only).

    Args:
        env_params: EnvironmentParams
        agent_params: AgentParams
        pos: (2,) current position
        velocity: (2,) current velocity

    Returns:
        new_velocity: (2,) updated velocity
        pos_shift: (2,) position shift from conveyor belt
    """
    n_walls = env_params.walls.shape[0]

    # Python-level short-circuit (static params)
    if n_walls == 0 or agent_params.wall_repel_strength == 0.0:
        return velocity, jnp.zeros(2)

    vecs = jenv.vectors_from_walls(env_params.walls, pos)  # (N_walls, 2)
    dists = jnp.linalg.norm(vecs, axis=-1)  # (N_walls,)
    normals = vecs / jnp.expand_dims(jnp.maximum(dists, 1e-8), axis=-1)  # (N_walls, 2)

    d = agent_params.wall_repel_distance
    v = agent_params.wall_repel_strength * agent_params.speed_mean
    thigmo = agent_params.thigmotaxis
    dt = agent_params.dt

    # Spring model
    spring_k = v ** 2 / d ** 2
    spring_accel = jnp.where(dists <= d, spring_k * (d - dists), 0.0)  # (N_walls,)
    accel_vecs = jnp.expand_dims(spring_accel, axis=-1) * normals
    accel = accel_vecs.sum(axis=0)
    dv = 3.0 * ((1.0 - thigmo) ** 2) * accel * dt

    # Conveyor belt model
    belt_speed = jnp.where(
        dists <= d,
        v * (1.0 - jnp.sqrt(jnp.maximum(1.0 - (d - dists) ** 2 / d ** 2, 0.0))),
        0.0,
    )
    speed_vecs = jnp.expand_dims(belt_speed, axis=-1) * normals
    belt_vel = speed_vecs.sum(axis=0)
    dx = 6.0 * (thigmo ** 2) * belt_vel * dt

    return velocity + dv, dx


def _handle_wall_collisions(env_params, agent_params, prev_pos, pos, velocity):
    """Handle wall collisions using lax.while_loop.

    Replaces the `while True` loop with bounded iteration (max 10).
    On collision: bounce velocity, recompute position.

    Args:
        env_params: EnvironmentParams
        prev_pos: (D,) previous position
        pos: (D,) proposed position
        velocity: (D,) current velocity

    Returns:
        pos: (D,) safe position
        velocity: (D,) bounced velocity
    """
    def cond_fn(carry):
        pos, velocity, prev_pos, iteration = carry
        proposed_step = jnp.stack([prev_pos, pos])
        collisions = jenv.check_wall_collisions(env_params.walls, proposed_step)
        has_collision = jnp.any(collisions)
        return has_collision & (iteration < 10)

    def body_fn(carry):
        pos, velocity, prev_pos, iteration = carry
        proposed_step = jnp.stack([prev_pos, pos])
        collisions = jenv.check_wall_collisions(env_params.walls, proposed_step)

        # Find first colliding wall
        collision_idx = jnp.argmax(collisions)
        wall = env_params.walls[collision_idx]

        # Bounce
        velocity = jax_utils.wall_bounce(velocity, wall)
        velocity = (0.5 * agent_params.speed_mean / jnp.maximum(jnp.linalg.norm(velocity), 1e-8)) * velocity

        # Recompute position from prev_pos
        pos = prev_pos + velocity * agent_params.dt
        return pos, velocity, prev_pos, iteration + 1

    init = (pos, velocity, prev_pos, jnp.array(0))
    pos, velocity, _, _ = jax.lax.while_loop(cond_fn, body_fn, init)
    return pos, velocity


def _measure_velocity(env_params, pos, prev_pos, dt):
    """Compute actual velocity from position delta."""
    d_pos = jenv.env_get_vectors(env_params, pos.reshape(1, -1), prev_pos.reshape(1, -1))
    return d_pos.reshape(-1) / dt


def _update_head_direction_2d(head_direction, measured_velocity, dt, tau):
    """Update head direction with exponential smoothing (2D)."""
    speed = jnp.linalg.norm(measured_velocity)
    immediate_hd = measured_velocity / jnp.maximum(speed, 1e-8)

    # Low-pass filter
    alpha = jnp.minimum(dt / tau, 1.0)
    new_hd = head_direction * (1.0 - alpha) + alpha * immediate_hd
    return new_hd / jnp.maximum(jnp.linalg.norm(new_hd), 1e-8)


# ---------------------------------------------------------------------------
# Main step function
# ---------------------------------------------------------------------------

def agent_step(env_params, agent_params, state, rng_key, drift_velocity=None):
    """Pure function: (state, rng) -> new_state. JIT and vmap compatible.

    Implements the 8-step Agent.update() as a pure function.

    Args:
        env_params: EnvironmentParams (static)
        agent_params: AgentParams (static)
        state: AgentState (dynamic pytree)
        rng_key: JAX PRNG key
        drift_velocity: optional (D,) drift target

    Returns:
        new AgentState
    """
    dt = agent_params.dt
    k1, k2 = jax.random.split(rng_key)

    # Save previous state
    prev_pos = state.pos
    prev_measured_velocity = state.measured_velocity

    # --- 2D path ---
    def step_2d(state):
        # Stochastic velocity update
        velocity, rot_vel, speed_normal = _stochastic_velocity_update_2d(
            agent_params, state, k1)

        # Drift velocity (if provided)
        if drift_velocity is not None:
            velocity = _drift_velocity_update(agent_params, velocity, drift_velocity)

        # Wall repulsion
        velocity, pos_shift = _wall_velocity_update_2d(
            env_params, agent_params, state.pos, velocity)

        # Propose new position
        pos = state.pos + pos_shift + velocity * dt

        # Handle wall collisions
        pos, velocity = _handle_wall_collisions(
            env_params, agent_params, state.pos, pos, velocity)

        # Boundary conditions
        in_env = jenv.check_in_rectangular_env(env_params, pos)
        pos = jnp.where(
            in_env,
            pos,
            jenv.apply_boundary_conditions_rectangular(env_params, pos),
        )

        # Measure actual velocity
        measured_vel = _measure_velocity(env_params, pos, state.pos, dt)
        measured_vel = jnp.where(
            jnp.linalg.norm(measured_vel) < 1e-10,
            1e-8 * jax.random.normal(k2, shape=(2,)),
            measured_vel,
        )

        # Head direction
        head_dir = _update_head_direction_2d(
            state.head_direction, measured_vel, dt,
            agent_params.head_direction_smoothing_timescale)

        # Rotational velocity measurement
        angle_now = jax_utils.get_angle(measured_vel)
        angle_before = jax_utils.get_angle(state.measured_velocity)
        meas_rot_vel = jax_utils.pi_domain(angle_now - angle_before) / dt

        # Distance travelled (environment-aware for periodic BCs)
        step_vec = jenv.env_get_vectors(
            env_params, pos.reshape(1, -1), state.pos.reshape(1, -1))
        dist = jnp.linalg.norm(step_vec) + state.distance_travelled

        return AgentState(
            t=state.t + dt,
            pos=pos,
            velocity=velocity,
            head_direction=head_dir,
            rotational_velocity=rot_vel,
            distance_travelled=dist,
            prev_pos=state.pos,
            measured_velocity=measured_vel,
            prev_measured_velocity=state.measured_velocity,
            speed=speed_normal,
        )

    # --- 1D path ---
    def step_1d(state):
        velocity = _stochastic_velocity_update_1d(agent_params, state, k1)

        if drift_velocity is not None:
            velocity = _drift_velocity_update(agent_params, velocity, drift_velocity)

        pos = state.pos + velocity * dt

        # Boundary conditions
        pos = jenv.apply_boundary_conditions_1d(env_params, pos)

        measured_vel = (pos - state.pos) / dt
        measured_vel = jnp.where(
            jnp.abs(measured_vel).sum() < 1e-10,
            jnp.array([1e-8]),
            measured_vel,
        )

        head_dir = jnp.sign(measured_vel)
        dist = jnp.abs(pos - state.pos).sum() + state.distance_travelled

        return AgentState(
            t=state.t + dt,
            pos=pos,
            velocity=velocity,
            head_direction=head_dir,
            rotational_velocity=jnp.array(0.0),
            distance_travelled=dist,
            prev_pos=state.pos,
            measured_velocity=measured_vel,
            prev_measured_velocity=state.measured_velocity,
            speed=jnp.linalg.norm(velocity),
        )

    # Python-level dispatch (not traced) since 1D/2D have different array shapes.
    # D is static (passed via static_argnums in jit), so this is safe.
    if env_params.D == 2:
        return step_2d(state)
    else:
        return step_1d(state)


# ---------------------------------------------------------------------------
# Full simulation via lax.scan
# ---------------------------------------------------------------------------

def simulate(env_params, agent_params, init_state, n_steps, rng_key,
             drift_velocity=None):
    """Run a full simulation trajectory via lax.scan.

    Following ALF BatchAgent pattern: pure functions + explicit state.

    Args:
        env_params: EnvironmentParams (static)
        agent_params: AgentParams (static)
        init_state: AgentState
        n_steps: int number of steps
        rng_key: JAX PRNG key
        drift_velocity: optional (D,) constant drift (or None)

    Returns:
        trajectory: AgentState with leading time axis (n_steps, ...)
    """
    keys = jax.random.split(rng_key, n_steps)

    def body(state, key):
        new_state = agent_step(env_params, agent_params, state, key,
                               drift_velocity=drift_velocity)
        return new_state, new_state

    _, trajectory = jax.lax.scan(body, init_state, keys)
    return trajectory

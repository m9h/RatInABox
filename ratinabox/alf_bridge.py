"""Bridge between RatInABox JAX backend and ALF Active Inference framework.

Connects RatInABox continuous spatial environments to ALF's discrete POMDP
generative model, enabling Active Inference agents to navigate using
biologically realistic spatial representations.

Key mappings:
    - A-matrix (observation model): PlaceCell firing rates at each grid position
    - B-matrix (transition model): Deterministic grid transitions for cardinal actions
    - C-vector (preferences): Goal location encoded as preferred PlaceCell pattern
    - D-prior: Uniform over discretized positions

Also provides continuous EFE for gradient-based action selection (bypasses
discretization entirely).

Usage:
    >>> from ratinabox.alf_bridge import ratinabox_to_generative_model, set_goal
    >>> from alf.agent import AnalyticAgent
    >>>
    >>> gm = ratinabox_to_generative_model(env, agent, place_cells)
    >>> set_goal(gm, goal_pos=[0.8, 0.8], env=env, place_cells=place_cells)
    >>> aif_agent = AnalyticAgent(gm)

References:
    ALF GenerativeModel: alf/generative_model.py
    ALF BatchAgent patterns: alf/jax_native.py
"""

import numpy as np
import jax
import jax.numpy as jnp

from ratinabox import jax_neurons
from ratinabox import jax_agent
from ratinabox import jax_environment as jenv


def ratinabox_to_generative_model(env, agent, place_cells, grid_resolution=20):
    """Discretize a RatInABox environment into an ALF GenerativeModel.

    Tiles the environment into a grid and computes:
    - A matrix from PlaceCell firing rates at each tile center
    - B matrix from deterministic transitions between adjacent tiles

    Args:
        env: RatInABox Environment (OOP, after init)
        agent: RatInABox Agent (OOP, after init)
        place_cells: RatInABox PlaceCells instance
        grid_resolution: Number of tiles per dimension

    Returns:
        alf.generative_model.GenerativeModel instance
    """
    from alf.generative_model import GenerativeModel

    env_params = env.to_jax_params()
    pc_params = place_cells.to_jax_params()

    extent = np.array(env.extent)
    n = grid_resolution

    if env.dimensionality == "2D":
        # Create grid of positions
        xs = np.linspace(extent[0], extent[1], n, endpoint=False) + (extent[1] - extent[0]) / (2 * n)
        ys = np.linspace(extent[2], extent[3], n, endpoint=False) + (extent[3] - extent[2]) / (2 * n)
        xx, yy = np.meshgrid(xs, ys)
        grid_positions = np.stack([xx.ravel(), yy.ravel()], axis=-1)  # (n*n, 2)
        n_states = n * n
    else:
        xs = np.linspace(extent[0], extent[1], n, endpoint=False) + (extent[1] - extent[0]) / (2 * n)
        grid_positions = xs.reshape(-1, 1)  # (n, 1)
        n_states = n

    # --- A matrix: PlaceCell firing rates at each grid position ---
    grid_pos_jax = jnp.array(grid_positions)
    A_raw = jax_neurons.place_cells_get_state(pc_params, env_params, grid_pos_jax)
    # A_raw shape: (n_cells, n_states)
    A = np.array(A_raw)
    # Normalize columns to sum to 1 (valid observation likelihood)
    col_sums = A.sum(axis=0, keepdims=True)
    col_sums = np.maximum(col_sums, 1e-8)
    A = A / col_sums

    n_obs = A.shape[0]

    # --- B matrix: deterministic transitions ---
    if env.dimensionality == "2D":
        # 5 actions: stay, up, down, left, right
        n_actions = 5
        B = np.zeros((n_states, n_states, n_actions))

        for s in range(n_states):
            row, col = divmod(s, n)

            # Action 0: stay
            B[s, s, 0] = 1.0

            # Action 1: up (increase y)
            s_up = s + n if row < n - 1 else s
            B[s_up, s, 1] = 1.0

            # Action 2: down (decrease y)
            s_down = s - n if row > 0 else s
            B[s_down, s, 2] = 1.0

            # Action 3: right (increase x)
            s_right = s + 1 if col < n - 1 else s
            B[s_right, s, 3] = 1.0

            # Action 4: left (decrease x)
            s_left = s - 1 if col > 0 else s
            B[s_left, s, 4] = 1.0
    else:
        # 1D: stay, right, left
        n_actions = 3
        B = np.zeros((n_states, n_states, n_actions))

        for s in range(n_states):
            B[s, s, 0] = 1.0  # stay
            s_right = min(s + 1, n_states - 1)
            B[s_right, s, 1] = 1.0  # right
            s_left = max(s - 1, 0)
            B[s_left, s, 2] = 1.0  # left

    # --- C vector: uniform preferences (no goal) ---
    C = np.zeros(n_obs)

    # --- D prior: uniform ---
    D = np.ones(n_states) / n_states

    gm = GenerativeModel(
        A=[A],
        B=[B],
        C=[C],
        D=[D],
    )

    # Store grid metadata for set_goal and pos_to_state
    gm._grid_positions = grid_positions
    gm._grid_resolution = grid_resolution
    gm._env = env

    return gm


def set_goal(gm, goal_pos, env, place_cells, sharpness=5.0):
    """Set C-vector preferences to encode a goal location.

    Computes PlaceCell firing at the goal position and sets
    C = sharpness * log(normalized_firing). This creates a
    sharp preference for observations consistent with the goal.

    Args:
        gm: GenerativeModel from ratinabox_to_generative_model
        goal_pos: (D,) goal position in environment coordinates
        env: RatInABox Environment
        place_cells: RatInABox PlaceCells instance
        sharpness: How strongly to prefer the goal (higher = sharper)
    """
    env_params = env.to_jax_params()
    pc_params = place_cells.to_jax_params()

    goal_jax = jnp.array(goal_pos)
    goal_fr = jax_neurons.place_cells_get_state(pc_params, env_params, goal_jax)
    goal_fr = np.array(goal_fr).ravel()

    # Normalize to valid distribution
    goal_fr = np.maximum(goal_fr, 1e-8)
    goal_fr = goal_fr / goal_fr.sum()

    # Log-preferences (ALF convention: C = log P(o))
    gm.C = [sharpness * np.log(goal_fr)]


def pos_to_state(gm, pos):
    """Convert continuous position to nearest discrete state index.

    Args:
        gm: GenerativeModel with _grid_positions metadata
        pos: (D,) continuous position

    Returns:
        int: nearest state index
    """
    dists = np.linalg.norm(gm._grid_positions - np.array(pos), axis=-1)
    return int(np.argmin(dists))


def state_to_pos(gm, state_idx):
    """Convert discrete state index to continuous position.

    Args:
        gm: GenerativeModel with _grid_positions metadata
        state_idx: int state index

    Returns:
        (D,) continuous position
    """
    return gm._grid_positions[state_idx]


# ---------------------------------------------------------------------------
# Continuous EFE (bypasses discretization)
# ---------------------------------------------------------------------------

def continuous_efe(pc_params, env_params, agent_params, agent_state,
                   action, C_preferred, rng_key):
    """Continuous Expected Free Energy for a proposed action.

    Differentiable w.r.t. action — enables gradient-based action selection
    without discretizing the environment.

    G(a) = -pragmatic - epistemic
         = -E[ln P(o')] - H[P(o'|s')]

    Args:
        pc_params: PlaceCellParams
        env_params: EnvironmentParams
        agent_params: AgentParams
        agent_state: AgentState
        action: (D,) drift_velocity (the action to evaluate)
        C_preferred: (n_obs,) log-preferences over observations
        rng_key: JAX PRNG key

    Returns:
        G: scalar EFE (lower = better)
    """
    # Predict next position under this action (simplified — no wall collisions,
    # which use lax.while_loop and block jax.grad)
    dt = agent_params.dt
    next_pos = agent_state.pos + action * dt
    # Clip to environment bounds (differentiable via jnp.clip)
    next_pos = jnp.clip(
        next_pos,
        env_params.extent[jnp.array([0, 2])],
        env_params.extent[jnp.array([1, 3])],
    )

    # Predict observation (PlaceCell firing at predicted position)
    obs = jax_neurons.place_cells_get_state(
        pc_params, env_params, next_pos)
    obs = obs.ravel()

    # Normalize to distribution
    obs_dist = obs / jnp.maximum(obs.sum(), 1e-8)
    obs_dist = jnp.maximum(obs_dist, 1e-8)

    # Pragmatic value: expected log-preference under predicted observations
    pragmatic = jnp.sum(obs_dist * C_preferred)

    # Epistemic value: negative entropy of observation distribution
    # (higher entropy = more uncertainty = more epistemic value)
    entropy = -jnp.sum(obs_dist * jnp.log(obs_dist))
    epistemic = entropy

    return -pragmatic - epistemic


def gradient_action_selection(pc_params, env_params, agent_params, agent_state,
                              C_preferred, rng_key, n_steps=10, lr=0.01):
    """Select action by gradient descent on continuous EFE.

    Optimizes drift_velocity to minimize Expected Free Energy,
    balancing goal-seeking (pragmatic) and exploration (epistemic).

    Args:
        pc_params: PlaceCellParams
        env_params: EnvironmentParams
        agent_params: AgentParams
        agent_state: AgentState
        C_preferred: (n_obs,) log-preferences
        rng_key: JAX PRNG key
        n_steps: gradient descent steps
        lr: learning rate

    Returns:
        (D,) optimized drift_velocity
    """
    D = env_params.D
    action = jnp.zeros(D)

    efe_grad_fn = jax.grad(
        lambda a: continuous_efe(
            pc_params, env_params, agent_params, agent_state,
            a, C_preferred, rng_key),
        argnums=0)

    def step(action, _):
        grad = efe_grad_fn(action)
        # Clip gradient for stability
        grad = jnp.clip(grad, -1.0, 1.0)
        action = action - lr * grad
        # Clip action magnitude to reasonable speed
        max_speed = agent_params.speed_mean * 3.0
        action = jnp.clip(action, -max_speed, max_speed)
        return action, None

    action, _ = jax.lax.scan(step, action, jnp.arange(n_steps))
    return action

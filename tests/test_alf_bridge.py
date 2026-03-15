"""Tests for ALF bridge — RatInABox to Active Inference integration.

Verifies:
1. ratinabox_to_generative_model produces valid A, B, C, D matrices
2. A matrix entries are non-negative, columns sum to 1
3. B matrix columns sum to 1 (valid transition probabilities)
4. continuous_efe returns finite values
5. jax.grad through continuous_efe produces finite gradients
6. gradient_action_selection returns a finite drift velocity
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest
import sys

# Skip all tests if alf is not importable
alf = pytest.importorskip("alf")

from ratinabox.Environment import Environment
from ratinabox.Agent import Agent
from ratinabox.Neurons import PlaceCells

from ratinabox.alf_bridge import (
    ratinabox_to_generative_model,
    set_goal,
    pos_to_state,
    state_to_pos,
    continuous_efe,
    gradient_action_selection,
)


@pytest.fixture
def env_2d():
    return Environment({"dimensionality": "2D"})


@pytest.fixture
def agent_2d(env_2d):
    return Agent(env_2d, {"dt": 0.01})


@pytest.fixture
def place_cells(agent_2d):
    return PlaceCells(agent_2d, {
        "n": 20,
        "description": "gaussian",
        "wall_geometry": "euclidean",
    })


@pytest.fixture
def rng():
    return jax.random.PRNGKey(42)


# ---------------------------------------------------------------------------
# GenerativeModel construction
# ---------------------------------------------------------------------------

class TestGenerativeModel:
    def test_creates_valid_gm(self, env_2d, agent_2d, place_cells):
        gm = ratinabox_to_generative_model(env_2d, agent_2d, place_cells,
                                           grid_resolution=10)
        assert gm.num_modalities == 1
        assert gm.num_factors == 1
        assert gm.num_states == [100]  # 10x10
        assert gm.num_obs == [20]  # 20 place cells
        assert gm.num_actions == [5]  # stay, up, down, left, right

    def test_A_matrix_valid(self, env_2d, agent_2d, place_cells):
        gm = ratinabox_to_generative_model(env_2d, agent_2d, place_cells,
                                           grid_resolution=10)
        A = gm.A[0]
        assert A.shape == (20, 100)
        assert np.all(A >= 0), "A matrix has negative entries"
        col_sums = A.sum(axis=0)
        assert np.allclose(col_sums, 1.0, atol=1e-5), (
            f"A columns don't sum to 1: {col_sums.min():.4f} - {col_sums.max():.4f}"
        )

    def test_B_matrix_valid(self, env_2d, agent_2d, place_cells):
        gm = ratinabox_to_generative_model(env_2d, agent_2d, place_cells,
                                           grid_resolution=10)
        B = gm.B[0]
        assert B.shape == (100, 100, 5)
        # Each column of B[:, :, a] should sum to 1
        for a in range(5):
            col_sums = B[:, :, a].sum(axis=0)
            assert np.allclose(col_sums, 1.0, atol=1e-5), (
                f"B[:,:,{a}] columns don't sum to 1"
            )

    def test_C_D_shapes(self, env_2d, agent_2d, place_cells):
        gm = ratinabox_to_generative_model(env_2d, agent_2d, place_cells,
                                           grid_resolution=10)
        assert gm.C[0].shape == (20,)
        assert gm.D[0].shape == (100,)
        assert np.allclose(gm.D[0].sum(), 1.0)

    def test_grid_metadata(self, env_2d, agent_2d, place_cells):
        gm = ratinabox_to_generative_model(env_2d, agent_2d, place_cells,
                                           grid_resolution=10)
        assert gm._grid_positions.shape == (100, 2)
        assert gm._grid_resolution == 10

    def test_1d_environment(self):
        env_1d = Environment({"dimensionality": "1D"})
        agent_1d = Agent(env_1d, {"dt": 0.01})
        pc_1d = PlaceCells(agent_1d, {"n": 10, "wall_geometry": "euclidean"})
        gm = ratinabox_to_generative_model(env_1d, agent_1d, pc_1d,
                                           grid_resolution=20)
        assert gm.num_states == [20]
        assert gm.num_actions == [3]  # stay, right, left


# ---------------------------------------------------------------------------
# Goal setting
# ---------------------------------------------------------------------------

class TestGoalSetting:
    def test_set_goal(self, env_2d, agent_2d, place_cells):
        gm = ratinabox_to_generative_model(env_2d, agent_2d, place_cells,
                                           grid_resolution=10)
        set_goal(gm, [0.8, 0.8], env_2d, place_cells)
        C = gm.C[0]
        assert C.shape == (20,)
        assert np.isfinite(C).all()
        # Goal preference should create non-uniform C
        assert not np.allclose(C, 0.0)

    def test_pos_to_state_roundtrip(self, env_2d, agent_2d, place_cells):
        gm = ratinabox_to_generative_model(env_2d, agent_2d, place_cells,
                                           grid_resolution=10)
        pos = np.array([0.5, 0.5])
        s = pos_to_state(gm, pos)
        pos_back = state_to_pos(gm, s)
        assert np.linalg.norm(pos - pos_back) < 0.1  # within one grid cell


# ---------------------------------------------------------------------------
# Continuous EFE
# ---------------------------------------------------------------------------

class TestContinuousEFE:
    def test_efe_finite(self, env_2d, agent_2d, place_cells, rng):
        env_params = env_2d.to_jax_params()
        agent_params = agent_2d.to_jax_params()
        state = agent_2d.to_jax_state()
        pc_params = place_cells.to_jax_params()
        C = jnp.zeros(20)

        action = jnp.array([0.05, 0.0])
        G = continuous_efe(pc_params, env_params, agent_params, state,
                           action, C, rng)
        assert jnp.isfinite(G)

    def test_efe_gradient_finite(self, env_2d, agent_2d, place_cells, rng):
        env_params = env_2d.to_jax_params()
        agent_params = agent_2d.to_jax_params()
        state = agent_2d.to_jax_state()
        pc_params = place_cells.to_jax_params()
        C = jnp.zeros(20)

        grad_fn = jax.grad(
            lambda a: continuous_efe(pc_params, env_params, agent_params,
                                     state, a, C, rng),
            argnums=0)
        action = jnp.array([0.05, 0.0])
        grad = grad_fn(action)
        assert grad.shape == (2,)
        assert jnp.isfinite(grad).all()


# ---------------------------------------------------------------------------
# Gradient action selection
# ---------------------------------------------------------------------------

class TestGradientActionSelection:
    def test_returns_finite_velocity(self, env_2d, agent_2d, place_cells, rng):
        env_params = env_2d.to_jax_params()
        agent_params = agent_2d.to_jax_params()
        state = agent_2d.to_jax_state()
        pc_params = place_cells.to_jax_params()
        C = jnp.zeros(20)

        action = gradient_action_selection(
            pc_params, env_params, agent_params, state,
            C, rng, n_steps=5, lr=0.01)
        assert action.shape == (2,)
        assert jnp.isfinite(action).all()

    def test_action_reasonable_magnitude(self, env_2d, agent_2d, place_cells, rng):
        env_params = env_2d.to_jax_params()
        agent_params = agent_2d.to_jax_params()
        state = agent_2d.to_jax_state()
        pc_params = place_cells.to_jax_params()
        C = jnp.zeros(20)

        action = gradient_action_selection(
            pc_params, env_params, agent_params, state,
            C, rng, n_steps=10, lr=0.01)
        speed = float(jnp.linalg.norm(action))
        # Should be within reasonable bounds
        assert speed < agent_params.speed_mean * 5.0

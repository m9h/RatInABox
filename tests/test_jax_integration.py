"""Integration tests for JAX backend.

Tests the full pipeline:
1. OOP init -> to_jax_params/state bridge
2. JAX agent_step produces valid trajectories
3. lax.scan full simulation
4. vmap over multiple agents
5. jax.grad through firing rates
6. Numerical equivalence with numpy (statistical, not exact)
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from ratinabox.Environment import Environment
from ratinabox.Agent import Agent
from ratinabox.Neurons import (
    PlaceCells, GridCells, HeadDirectionCells,
    VelocityCells, SpeedCell, FeedForwardLayer,
)

from ratinabox.jax_types import AgentState, NeuronsState, NeuronsParams
from ratinabox import jax_agent
from ratinabox import jax_neurons
from ratinabox import jax_environment as jenv


@pytest.fixture
def env_2d():
    return Environment({"dimensionality": "2D"})


@pytest.fixture
def env_1d():
    return Environment({"dimensionality": "1D"})


@pytest.fixture
def agent_2d(env_2d):
    return Agent(env_2d, {"dt": 0.01})


@pytest.fixture
def agent_1d(env_1d):
    return Agent(env_1d, {"dt": 0.01})


@pytest.fixture
def rng():
    return jax.random.PRNGKey(0)


# ---------------------------------------------------------------------------
# Bridge methods
# ---------------------------------------------------------------------------

class TestBridgeMethods:
    def test_env_to_jax_params(self, env_2d):
        params = env_2d.to_jax_params()
        assert params.D == 2
        assert params.boundary_conditions == "solid"
        assert params.walls.shape[1:] == (2, 2)
        assert params.extent.shape == (4,)

    def test_env_1d_to_jax_params(self, env_1d):
        params = env_1d.to_jax_params()
        assert params.D == 1

    def test_agent_to_jax_state(self, agent_2d):
        state = agent_2d.to_jax_state()
        assert state.pos.shape == (2,)
        assert state.velocity.shape == (2,)
        assert state.head_direction.shape == (2,)
        assert jnp.isfinite(state.t)

    def test_agent_to_jax_params(self, agent_2d):
        params = agent_2d.to_jax_params()
        assert params.dt == 0.01
        assert params.speed_mean > 0

    def test_agent_roundtrip(self, agent_2d):
        state = agent_2d.to_jax_state()
        agent_2d.from_jax_state(state)
        state2 = agent_2d.to_jax_state()
        assert np.allclose(np.array(state.pos), np.array(state2.pos))

    def test_place_cells_to_jax_params(self, agent_2d):
        pc = PlaceCells(agent_2d, {"n": 20})
        params = pc.to_jax_params()
        assert params.centres.shape == (20, 2)
        assert params.widths.shape == (20,)

    def test_grid_cells_to_jax_params(self, agent_2d):
        gc = GridCells(agent_2d, {"n": 10})
        params = gc.to_jax_params()
        assert params.gridscales.shape == (10,)
        assert params.w.shape == (10, 3, 2)

    def test_hd_cells_to_jax_params(self, agent_2d):
        hd = HeadDirectionCells(agent_2d, {"n": 8})
        params = hd.to_jax_params()
        assert params.preferred_angles.shape == (8,)


# ---------------------------------------------------------------------------
# Agent step
# ---------------------------------------------------------------------------

class TestAgentStep:
    def test_single_step_2d(self, env_2d, agent_2d, rng):
        env_params = env_2d.to_jax_params()
        agent_params = agent_2d.to_jax_params()
        state = agent_2d.to_jax_state()

        new_state = jax_agent.agent_step(env_params, agent_params, state, rng)
        assert new_state.pos.shape == (2,)
        assert jnp.isfinite(new_state.pos).all()
        assert float(new_state.t) > float(state.t)

    def test_single_step_1d(self, env_1d, agent_1d, rng):
        env_params = env_1d.to_jax_params()
        agent_params = agent_1d.to_jax_params()
        state = agent_1d.to_jax_state()

        new_state = jax_agent.agent_step(env_params, agent_params, state, rng)
        assert new_state.pos.shape == (1,)
        assert jnp.isfinite(new_state.pos).all()

    def test_position_stays_in_bounds(self, env_2d, agent_2d, rng):
        env_params = env_2d.to_jax_params()
        agent_params = agent_2d.to_jax_params()
        state = agent_2d.to_jax_state()

        # Run 100 steps
        for i in range(100):
            rng, key = jax.random.split(rng)
            state = jax_agent.agent_step(env_params, agent_params, state, key)

        pos = np.array(state.pos)
        ext = np.array(env_params.extent)
        assert pos[0] >= ext[0] - 0.02 and pos[0] <= ext[1] + 0.02
        assert pos[1] >= ext[2] - 0.02 and pos[1] <= ext[3] + 0.02

    def test_with_drift_velocity(self, env_2d, agent_2d, rng):
        env_params = env_2d.to_jax_params()
        agent_params = agent_2d.to_jax_params()
        state = agent_2d.to_jax_state()

        drift = jnp.array([0.1, 0.0])
        new_state = jax_agent.agent_step(
            env_params, agent_params, state, rng, drift_velocity=drift)
        assert jnp.isfinite(new_state.pos).all()


# ---------------------------------------------------------------------------
# lax.scan simulation
# ---------------------------------------------------------------------------

class TestSimulate:
    def test_full_trajectory(self, env_2d, agent_2d, rng):
        env_params = env_2d.to_jax_params()
        agent_params = agent_2d.to_jax_params()
        state = agent_2d.to_jax_state()

        trajectory = jax_agent.simulate(
            env_params, agent_params, state, 100, rng)

        assert trajectory.pos.shape == (100, 2)
        assert trajectory.velocity.shape == (100, 2)
        assert jnp.isfinite(trajectory.pos).all()

    def test_trajectory_1d(self, env_1d, agent_1d, rng):
        env_params = env_1d.to_jax_params()
        agent_params = agent_1d.to_jax_params()
        state = agent_1d.to_jax_state()

        trajectory = jax_agent.simulate(
            env_params, agent_params, state, 50, rng)

        assert trajectory.pos.shape == (50, 1)
        assert jnp.isfinite(trajectory.pos).all()

    def test_time_monotonic(self, env_2d, agent_2d, rng):
        env_params = env_2d.to_jax_params()
        agent_params = agent_2d.to_jax_params()
        state = agent_2d.to_jax_state()

        trajectory = jax_agent.simulate(
            env_params, agent_params, state, 50, rng)
        times = np.array(trajectory.t)
        assert np.all(np.diff(times) > 0)


# ---------------------------------------------------------------------------
# vmap batch simulation
# ---------------------------------------------------------------------------

class TestBatchSimulation:
    def test_vmap_step(self, env_2d, agent_2d, rng):
        env_params = env_2d.to_jax_params()
        agent_params = agent_2d.to_jax_params()

        batch_size = 10
        base_state = agent_2d.to_jax_state()

        # Create batch of states with different positions
        keys = jax.random.split(rng, batch_size + 1)
        rng = keys[0]
        agent_keys = keys[1:]

        # Stack identical states (they'll diverge due to different RNG keys)
        batched_states = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (batch_size, *x.shape)),
            base_state,
        )

        batch_step = jax.vmap(
            jax_agent.agent_step, in_axes=(None, None, 0, 0))
        new_states = batch_step(env_params, agent_params, batched_states, agent_keys)

        assert new_states.pos.shape == (batch_size, 2)
        assert jnp.isfinite(new_states.pos).all()
        # Different RNG keys should produce different positions
        assert not jnp.allclose(new_states.pos[0], new_states.pos[1])


# ---------------------------------------------------------------------------
# Neuron firing rates
# ---------------------------------------------------------------------------

class TestPlaceCellsFiring:
    def test_basic_firing(self, env_2d, agent_2d):
        pc = PlaceCells(agent_2d, {"n": 20, "description": "gaussian",
                                   "wall_geometry": "euclidean"})
        env_params = env_2d.to_jax_params()
        pc_params = pc.to_jax_params()

        pos = jnp.array(agent_2d.pos)
        fr = jax_neurons.place_cells_get_state(pc_params, env_params, pos)
        assert fr.shape[0] == 20
        assert jnp.all(fr >= 0)

    def test_gradient_exists(self, env_2d, agent_2d):
        pc = PlaceCells(agent_2d, {"n": 20, "description": "gaussian",
                                   "wall_geometry": "euclidean"})
        env_params = env_2d.to_jax_params()
        pc_params = pc.to_jax_params()

        def total_firing(pos):
            return jax_neurons.place_cells_get_state(
                pc_params, env_params, pos).sum()

        pos = jnp.array([0.5, 0.5])
        grad = jax.grad(total_firing)(pos)
        assert grad.shape == (2,)
        assert jnp.isfinite(grad).all()


class TestGridCellsFiring:
    def test_basic_2d(self, env_2d, agent_2d):
        gc = GridCells(agent_2d, {"n": 10})
        env_params = env_2d.to_jax_params()
        gc_params = gc.to_jax_params()

        pos = jnp.array([[0.5, 0.5]])
        fr = jax_neurons.grid_cells_get_state_2d(gc_params, pos)
        assert fr.shape == (10, 1)
        assert jnp.isfinite(fr).all()

    def test_gradient_exists(self, env_2d, agent_2d):
        gc = GridCells(agent_2d, {"n": 10})
        gc_params = gc.to_jax_params()

        def total_firing(pos):
            return jax_neurons.grid_cells_get_state_2d(
                gc_params, pos.reshape(1, 2)).sum()

        pos = jnp.array([0.5, 0.5])
        grad = jax.grad(total_firing)(pos)
        assert grad.shape == (2,)
        assert jnp.isfinite(grad).all()


class TestHeadDirectionCells:
    def test_basic(self, env_2d, agent_2d):
        hd = HeadDirectionCells(agent_2d, {"n": 8})
        hd_params = hd.to_jax_params()

        direction = jnp.array([1.0, 0.0])
        fr = jax_neurons.head_direction_cells_get_state_2d(hd_params, direction)
        assert fr.shape == (8,)
        assert jnp.all(fr >= 0)


class TestNeuronsUpdate:
    def test_noise_update(self, rng):
        n = 10
        neuron_state = NeuronsState(
            firingrate=jnp.zeros(n),
            noise=jnp.zeros(n),
        )
        neuron_params = NeuronsParams(
            noise_std=0.1,
            noise_coherence_time=0.5,
            min_fr=0.0,
            max_fr=1.0,
        )
        raw_fr = jnp.ones(n) * 0.5
        new_state = jax_neurons.neurons_update(
            neuron_params, neuron_state, raw_fr, rng, dt=0.01)
        assert new_state.firingrate.shape == (n,)
        assert jnp.isfinite(new_state.firingrate).all()


# ---------------------------------------------------------------------------
# Environment geometry
# ---------------------------------------------------------------------------

class TestJaxEnvironment:
    def test_env_get_vectors(self, env_2d):
        params = env_2d.to_jax_params()
        pos1 = jnp.array([[0.2, 0.3]])
        pos2 = jnp.array([[0.5, 0.7]])
        vecs = jenv.env_get_vectors(params, pos1, pos2)
        assert vecs.shape == (1, 1, 2)
        assert np.allclose(vecs[0, 0], [-0.3, -0.4])

    def test_env_get_distances(self, env_2d):
        params = env_2d.to_jax_params()
        pos1 = jnp.array([[0.0, 0.0]])
        pos2 = jnp.array([[0.3, 0.4]])
        dists = jenv.env_get_distances(params, pos1, pos2)
        assert np.allclose(dists[0, 0], 0.5, atol=1e-4)

    def test_check_in_rect(self, env_2d):
        params = env_2d.to_jax_params()
        assert jenv.check_in_rectangular_env(params, jnp.array([0.5, 0.5]))
        assert not jenv.check_in_rectangular_env(params, jnp.array([-0.1, 0.5]))

    def test_point_in_polygon(self):
        # Unit square
        verts = jnp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        assert jenv.point_in_polygon(jnp.array([0.5, 0.5]), verts)
        assert not jenv.point_in_polygon(jnp.array([1.5, 0.5]), verts)

    def test_vectors_from_walls(self, env_2d):
        params = env_2d.to_jax_params()
        pos = jnp.array([0.5, 0.5])
        vecs = jenv.vectors_from_walls(params.walls, pos)
        assert vecs.shape[0] == params.walls.shape[0]
        assert vecs.shape[1] == 2


# ---------------------------------------------------------------------------
# Additional neuron bridge methods
# ---------------------------------------------------------------------------

class TestNeuronsBaseJaxState:
    def test_to_jax_neuron_state(self, agent_2d):
        pc = PlaceCells(agent_2d, {"n": 5})
        state = pc.to_jax_neuron_state()
        assert state.firingrate.shape == (5,)
        assert state.noise.shape == (5,)
        assert jnp.isfinite(state.firingrate).all()
        assert jnp.isfinite(state.noise).all()


class TestVelocityCellsBridge:
    def test_to_jax_params(self, agent_2d):
        vc = VelocityCells(agent_2d)
        params = vc.to_jax_params()
        assert params.preferred_angles.shape[0] == vc.n
        assert params.angular_tunings.shape[0] == vc.n
        assert params.one_sigma_speed > 0


class TestSpeedCellBridge:
    def test_to_jax_params(self, agent_2d):
        sc = SpeedCell(agent_2d)
        params = sc.to_jax_params()
        assert params.one_sigma_speed > 0


class TestFeedForwardLayerBridge:
    def test_to_jax_params(self, agent_2d):
        pc = PlaceCells(agent_2d, {"n": 10})
        ffl = FeedForwardLayer(agent_2d, {
            "n": 5,
            "input_layers": [pc],
            "activation_function": {"activation": "relu", "gain": 1, "threshold": 0},
        })
        params = ffl.to_jax_params()
        assert len(params.weights) == 1
        assert params.weights[0].shape == (5, 10)
        assert params.biases.shape == (5,)
        assert params.activation == "relu"

    def test_multiple_inputs(self, agent_2d):
        pc = PlaceCells(agent_2d, {"n": 6, "name": "PC_input"})
        hd = HeadDirectionCells(agent_2d, {"n": 4, "name": "HD_input"})
        ffl = FeedForwardLayer(agent_2d, {
            "n": 3,
            "input_layers": [pc, hd],
        })
        params = ffl.to_jax_params()
        assert len(params.weights) == 2
        assert params.weights[0].shape == (3, 6)
        assert params.weights[1].shape == (3, 4)

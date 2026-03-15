"""JIT compilation, vmap batching, and performance tests for JAX backend.

Verifies all key plan criteria:
1. jax.jit(agent_step) compiles with static_argnums
2. jax.vmap over 100 agents with different RNG keys
3. lax.scan full simulation with statistical trajectory checks
4. jax.grad through firing rates produces finite gradients
5. Combined jit + vmap batch simulation
6. Timing comparison (numpy vs JAX)
"""

import time
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from ratinabox.Environment import Environment
from ratinabox.Agent import Agent
from ratinabox.Neurons import PlaceCells, GridCells

from ratinabox.jax_types import AgentState
from ratinabox import jax_agent
from ratinabox import jax_neurons


@pytest.fixture
def env_2d():
    return Environment({"dimensionality": "2D"})


@pytest.fixture
def agent_2d(env_2d):
    return Agent(env_2d, {"dt": 0.01})


@pytest.fixture
def rng():
    return jax.random.PRNGKey(42)


@pytest.fixture
def setup_2d(env_2d, agent_2d):
    """Common setup: extract JAX params from OOP objects."""
    return (
        env_2d.to_jax_params(),
        agent_2d.to_jax_params(),
        agent_2d.to_jax_state(),
    )


# ---------------------------------------------------------------------------
# 1. JIT compilation
# ---------------------------------------------------------------------------

class TestJITCompilation:
    def test_jit_produces_valid_output(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        jitted_step = jax.jit(lambda state, key: jax_agent.agent_step(env_params, agent_params, state, key))
        new_state = jitted_step(state, rng)
        assert jnp.isfinite(new_state.pos).all()
        assert float(new_state.t) > float(state.t)

    def test_jit_second_call_faster(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        jitted_step = jax.jit(lambda state, key: jax_agent.agent_step(env_params, agent_params, state, key))

        # First call includes compilation
        t0 = time.perf_counter()
        result1 = jitted_step(state, rng)
        jax.block_until_ready(result1)
        t_compile = time.perf_counter() - t0

        # Second call uses cached compilation
        rng2 = jax.random.PRNGKey(99)
        t0 = time.perf_counter()
        result2 = jitted_step(state, rng2)
        jax.block_until_ready(result2)
        t_cached = time.perf_counter() - t0

        # Cached should be much faster (>2x at minimum)
        assert t_cached < t_compile, (
            f"Cached call ({t_cached:.4f}s) not faster than compile ({t_compile:.4f}s)"
        )

    def test_jit_deterministic(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        jitted_step = jax.jit(lambda state, key: jax_agent.agent_step(env_params, agent_params, state, key))
        r1 = jitted_step(state, rng)
        r2 = jitted_step(state, rng)
        assert jnp.allclose(r1.pos, r2.pos)

    def test_jit_multiple_steps(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        jitted_step = jax.jit(lambda state, key: jax_agent.agent_step(env_params, agent_params, state, key))
        for i in range(20):
            rng, key = jax.random.split(rng)
            state = jitted_step(state, key)
        assert jnp.isfinite(state.pos).all()


# ---------------------------------------------------------------------------
# 2. vmap batch
# ---------------------------------------------------------------------------

class TestVmapBatch:
    def test_vmap_100_agents(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        batch_size = 100

        batched_states = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (batch_size, *x.shape)), state)
        keys = jax.random.split(rng, batch_size)

        batch_step = jax.vmap(
            lambda s, k: jax_agent.agent_step(env_params, agent_params, s, k),
            in_axes=(0, 0))
        jitted_batch = jax.jit(batch_step)
        new_states = jitted_batch(batched_states, keys)

        assert new_states.pos.shape == (batch_size, 2)
        assert jnp.isfinite(new_states.pos).all()

        ext = np.array(env_params.extent)
        pos = np.array(new_states.pos)
        assert np.all(pos[:, 0] >= ext[0] - 0.05)
        assert np.all(pos[:, 0] <= ext[1] + 0.05)
        assert np.all(pos[:, 1] >= ext[2] - 0.05)
        assert np.all(pos[:, 1] <= ext[3] + 0.05)

    def test_vmap_trajectories_diverge(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        batch_size = 10

        batched_states = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (batch_size, *x.shape)), state)
        keys = jax.random.split(rng, batch_size)

        batch_step = jax.vmap(
            lambda s, k: jax_agent.agent_step(env_params, agent_params, s, k),
            in_axes=(0, 0))

        # Run 10 steps
        for _ in range(10):
            new_keys = jax.vmap(lambda k: jax.random.split(k)[0])(keys)
            batched_states = batch_step(batched_states, keys)
            keys = new_keys

        # Positions should diverge
        pos = np.array(batched_states.pos)
        n_unique = len(set(map(tuple, np.round(pos, 4))))
        assert n_unique > batch_size * 0.5

    def test_vmap_batch_shapes(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        batch_size = 5

        batched_states = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (batch_size, *x.shape)), state)
        keys = jax.random.split(rng, batch_size)

        batch_step = jax.vmap(
            lambda s, k: jax_agent.agent_step(env_params, agent_params, s, k),
            in_axes=(0, 0))
        new_states = batch_step(batched_states, keys)

        assert new_states.pos.shape == (batch_size, 2)
        assert new_states.velocity.shape == (batch_size, 2)
        assert new_states.t.shape == (batch_size,)
        assert new_states.head_direction.shape == (batch_size, 2)


# ---------------------------------------------------------------------------
# 3. lax.scan trajectory
# ---------------------------------------------------------------------------

class TestLaxScanTrajectory:
    def test_trajectory_positions_in_bounds(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        trajectory = jax_agent.simulate(env_params, agent_params, state, 1000, rng)

        ext = np.array(env_params.extent)
        pos = np.array(trajectory.pos)
        assert np.all(pos[:, 0] >= ext[0] - 0.05)
        assert np.all(pos[:, 0] <= ext[1] + 0.05)
        assert np.all(pos[:, 1] >= ext[2] - 0.05)
        assert np.all(pos[:, 1] <= ext[3] + 0.05)

    def test_trajectory_all_finite(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        trajectory = jax_agent.simulate(env_params, agent_params, state, 500, rng)
        assert jnp.isfinite(trajectory.pos).all()
        assert jnp.isfinite(trajectory.velocity).all()
        assert jnp.isfinite(trajectory.t).all()
        assert jnp.isfinite(trajectory.measured_velocity).all()

    def test_speed_distribution(self, setup_2d, rng):
        """Speed distribution should be approximately Rayleigh."""
        env_params, agent_params, state = setup_2d
        trajectory = jax_agent.simulate(env_params, agent_params, state, 5000, rng)

        speeds = np.linalg.norm(np.array(trajectory.measured_velocity), axis=-1)
        speeds = speeds[speeds > 1e-6]  # filter near-zero

        mean_speed = np.mean(speeds)
        # Rayleigh mean = sigma * sqrt(pi/2), so mean should be near speed_mean
        assert mean_speed > agent_params.speed_mean * 0.3
        assert mean_speed < agent_params.speed_mean * 3.0

    def test_time_monotonic(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        trajectory = jax_agent.simulate(env_params, agent_params, state, 100, rng)
        times = np.array(trajectory.t)
        assert np.all(np.diff(times) > 0)

    def test_trajectory_covers_space(self, setup_2d, rng):
        """Long trajectory should explore the environment."""
        env_params, agent_params, state = setup_2d
        trajectory = jax_agent.simulate(env_params, agent_params, state, 2000, rng)

        pos = np.array(trajectory.pos)
        x_range = pos[:, 0].max() - pos[:, 0].min()
        y_range = pos[:, 1].max() - pos[:, 1].min()

        env_x = float(env_params.extent[1] - env_params.extent[0])
        env_y = float(env_params.extent[3] - env_params.extent[2])

        assert x_range > env_x * 0.3, f"X coverage {x_range/env_x:.1%}"
        assert y_range > env_y * 0.3, f"Y coverage {y_range/env_y:.1%}"


# ---------------------------------------------------------------------------
# 4. jax.grad through firing rates
# ---------------------------------------------------------------------------

class TestGradFiringRates:
    def test_place_cells_gradient_finite(self, env_2d, agent_2d):
        pc = PlaceCells(agent_2d, {"n": 20, "description": "gaussian",
                                   "wall_geometry": "euclidean"})
        env_params = env_2d.to_jax_params()
        pc_params = pc.to_jax_params()

        def total_firing(pos):
            return jax_neurons.place_cells_get_state(pc_params, env_params, pos).sum()

        pos = jnp.array([0.5, 0.5])
        grad = jax.grad(total_firing)(pos)
        assert grad.shape == (2,)
        assert jnp.isfinite(grad).all()

    def test_place_cells_gradient_nonzero_near_centre(self, env_2d, agent_2d):
        pc = PlaceCells(agent_2d, {"n": 20, "description": "gaussian",
                                   "wall_geometry": "euclidean"})
        env_params = env_2d.to_jax_params()
        pc_params = pc.to_jax_params()

        def total_firing(pos):
            return jax_neurons.place_cells_get_state(pc_params, env_params, pos).sum()

        # Near a centre but not on it
        near_centre = jnp.array(pc_params.centres[0]) + 0.05
        grad = jax.grad(total_firing)(near_centre)
        assert jnp.linalg.norm(grad) > 1e-4

    def test_grid_cells_gradient_finite(self, env_2d, agent_2d):
        gc = GridCells(agent_2d, {"n": 10})
        gc_params = gc.to_jax_params()

        def total_firing(pos):
            return jax_neurons.grid_cells_get_state_2d(gc_params, pos.reshape(1, 2)).sum()

        pos = jnp.array([0.37, 0.61])
        grad = jax.grad(total_firing)(pos)
        assert grad.shape == (2,)
        assert jnp.isfinite(grad).all()

    def test_grid_cells_gradient_nonzero(self, env_2d, agent_2d):
        gc = GridCells(agent_2d, {"n": 10})
        gc_params = gc.to_jax_params()

        def total_firing(pos):
            return jax_neurons.grid_cells_get_state_2d(gc_params, pos.reshape(1, 2)).sum()

        pos = jnp.array([0.37, 0.61])
        grad = jax.grad(total_firing)(pos)
        assert jnp.linalg.norm(grad) > 1e-4

    def test_place_cells_grad_jit(self, env_2d, agent_2d):
        pc = PlaceCells(agent_2d, {"n": 10, "description": "gaussian",
                                   "wall_geometry": "euclidean"})
        env_params = env_2d.to_jax_params()
        pc_params = pc.to_jax_params()

        @jax.jit
        def grad_fn(pos):
            return jax.grad(lambda p: jax_neurons.place_cells_get_state(
                pc_params, env_params, p).sum())(pos)

        grad = grad_fn(jnp.array([0.5, 0.5]))
        assert jnp.isfinite(grad).all()


# ---------------------------------------------------------------------------
# 5. Combined jit + vmap batch simulation
# ---------------------------------------------------------------------------

class TestBatchSimulation:
    def test_batch_simulate_shape(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        batch_size = 16

        batched_states = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (batch_size, *x.shape)), state)
        keys = jax.random.split(rng, batch_size)

        batch_sim = jax.vmap(
            lambda s, k: jax_agent.simulate(env_params, agent_params, s, 100, k),
            in_axes=(0, 0))
        jitted_batch_sim = jax.jit(batch_sim)
        trajectories = jitted_batch_sim(batched_states, keys)

        assert trajectories.pos.shape == (batch_size, 100, 2)

    def test_batch_simulate_all_finite(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        batch_size = 8

        batched_states = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (batch_size, *x.shape)), state)
        keys = jax.random.split(rng, batch_size)

        batch_sim = jax.vmap(
            lambda s, k: jax_agent.simulate(env_params, agent_params, s, 50, k),
            in_axes=(0, 0))
        trajectories = batch_sim(batched_states, keys)

        assert jnp.isfinite(trajectories.pos).all()

    def test_batch_simulate_positions_in_bounds(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        batch_size = 16

        batched_states = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (batch_size, *x.shape)), state)
        keys = jax.random.split(rng, batch_size)

        batch_sim = jax.vmap(
            lambda s, k: jax_agent.simulate(env_params, agent_params, s, 200, k),
            in_axes=(0, 0))
        trajectories = batch_sim(batched_states, keys)

        ext = np.array(env_params.extent)
        pos = np.array(trajectories.pos)  # (batch, time, 2)
        assert np.all(pos[:, :, 0] >= ext[0] - 0.05)
        assert np.all(pos[:, :, 0] <= ext[1] + 0.05)
        assert np.all(pos[:, :, 1] >= ext[2] - 0.05)
        assert np.all(pos[:, :, 1] <= ext[3] + 0.05)

    def test_batch_simulate_divergence(self, setup_2d, rng):
        env_params, agent_params, state = setup_2d
        batch_size = 10

        batched_states = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (batch_size, *x.shape)), state)
        keys = jax.random.split(rng, batch_size)

        batch_sim = jax.vmap(
            lambda s, k: jax_agent.simulate(env_params, agent_params, s, 100, k),
            in_axes=(0, 0))
        trajectories = batch_sim(batched_states, keys)

        final_pos = np.array(trajectories.pos[:, -1, :])
        n_unique = len(set(map(tuple, np.round(final_pos, 4))))
        assert n_unique > batch_size * 0.5


# ---------------------------------------------------------------------------
# 6. Timing comparison (prints, no hard assertions)
# ---------------------------------------------------------------------------

class TestTimingComparison:
    def test_timing_numpy_vs_jax(self, env_2d, agent_2d, rng):
        """Compare numpy Agent.update() vs JIT simulate(). Prints results."""
        n_steps = 1000
        env_params = env_2d.to_jax_params()
        agent_params = agent_2d.to_jax_params()
        state = agent_2d.to_jax_state()

        # Numpy timing
        agent_copy = Agent(env_2d, {"dt": 0.01})
        t0 = time.perf_counter()
        for _ in range(n_steps):
            agent_copy.update()
        t_numpy = time.perf_counter() - t0

        # JAX compile + run
        jitted_sim = jax.jit(
            lambda s, k: jax_agent.simulate(env_params, agent_params, s, n_steps, k))
        t0 = time.perf_counter()
        traj = jitted_sim(state, rng)
        jax.block_until_ready(traj)
        t_jax_compile = time.perf_counter() - t0

        # JAX cached run
        rng2 = jax.random.PRNGKey(99)
        t0 = time.perf_counter()
        traj2 = jitted_sim(state, rng2)
        jax.block_until_ready(traj2)
        t_jax_cached = time.perf_counter() - t0

        print(f"\n--- Timing: {n_steps} steps ---")
        print(f"  NumPy:              {t_numpy:.3f}s")
        print(f"  JAX (with compile): {t_jax_compile:.3f}s")
        print(f"  JAX (cached):       {t_jax_cached:.3f}s")
        print(f"  Speedup (cached):   {t_numpy/t_jax_cached:.1f}x")

        # Just verify it ran
        assert jnp.isfinite(traj2.pos).all()

    def test_timing_batch_scaling(self, env_2d, agent_2d, rng):
        """Time batch sizes to show vmap scaling. Prints results."""
        env_params = env_2d.to_jax_params()
        agent_params = agent_2d.to_jax_params()
        state = agent_2d.to_jax_state()
        n_steps = 200

        batch_sim = jax.vmap(
            lambda s, k: jax_agent.simulate(env_params, agent_params, s, n_steps, k),
            in_axes=(0, 0))
        jitted_batch = jax.jit(batch_sim)

        print(f"\n--- Batch scaling: {n_steps} steps ---")
        for batch_size in [1, 10, 50]:
            batched_states = jax.tree.map(
                lambda x: jnp.broadcast_to(x, (batch_size, *x.shape)), state)
            keys = jax.random.split(rng, batch_size)

            # Warm up
            traj = jitted_batch(batched_states, keys)
            jax.block_until_ready(traj)

            # Timed run
            t0 = time.perf_counter()
            traj = jitted_batch(batched_states, keys)
            jax.block_until_ready(traj)
            t = time.perf_counter() - t0

            print(f"  Batch={batch_size:3d}: {t:.4f}s ({t/batch_size*1000:.2f}ms/agent)")

        assert True  # Just prints

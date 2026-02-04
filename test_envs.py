"""
Edge-case tests for the cart-pole environments.

These cover the failure modes that are easy to miss and hard to notice: bad
actions poisoning the state, observations escaping their declared bounds, and
the environment being stepped before it is reset.

Run:
    python3 test_envs.py
"""

import numpy as np

from envs import SinglePendulumEnv, DoublePendulumEnv


def _fresh(env_cls, **kw):
    env = env_cls(start_upright=True, terminate_angle=1.5, **kw)
    env.reset(seed=0)
    return env


def test_force_is_clamped():
    env = _fresh(SinglePendulumEnv, track_speed=0.6)
    for force in (99.0, -99.0, 0.0):
        obs, _, _, _, info = env.step(np.array([force], dtype=np.float32))
        assert abs(info["force"]) <= env.max_force + 1e-6
        assert np.isfinite(obs).all()


def test_non_finite_action_does_not_poison_state():
    env = _fresh(SinglePendulumEnv, track_speed=0.6)
    for bad in (np.nan, np.inf, -np.inf):
        env.reset(seed=0)
        obs, _, _, _, _ = env.step(np.array([bad], dtype=np.float32))
        assert np.isfinite(obs).all(), f"{bad} produced {obs}"


def test_step_before_reset_raises():
    env = SinglePendulumEnv(start_upright=True)
    try:
        env.step(np.array([0.0], dtype=np.float32))
    except RuntimeError:
        return
    raise AssertionError("stepping before reset() should raise RuntimeError")


def test_observations_stay_in_declared_bounds():
    rng = np.random.default_rng(0)
    for env_cls, kw in ((SinglePendulumEnv, {"track_speed": 0.6}),
                        (DoublePendulumEnv, {})):
        env = _fresh(env_cls, **kw)
        for _ in range(20000):
            action = np.array([rng.uniform(-10, 10)], dtype=np.float32)
            obs, _, terminated, truncated, _ = env.step(action)
            assert env.observation_space.contains(obs), (
                f"{env_cls.__name__}: {obs} outside declared space")
            if terminated or truncated:
                env.reset()


def test_episode_terminates_on_fall():
    for env_cls in (SinglePendulumEnv, DoublePendulumEnv):
        env = env_cls(start_upright=True, terminate_angle=0.3)
        env.reset(seed=0)
        terminated = False
        for _ in range(300):
            _, _, terminated, _, _ = env.step(np.array([10.0], dtype=np.float32))
            if terminated:
                break
        assert terminated, f"{env_cls.__name__} never terminated"


def test_truncates_at_max_steps():
    env = SinglePendulumEnv(start_upright=True, terminate_angle=np.pi)
    env.reset(seed=0)
    steps = 0
    truncated = False
    while True:
        _, _, terminated, truncated, _ = env.step(np.array([0.0], dtype=np.float32))
        steps += 1
        if truncated or terminated:
            break
    assert truncated and steps == env.max_steps, f"stopped at {steps}"


def test_reset_clears_episode_counter():
    env = SinglePendulumEnv(start_upright=True, terminate_angle=1.5)
    env.reset(seed=0)
    for _ in range(5):
        env.step(np.array([1.0], dtype=np.float32))
    env.reset(seed=0)
    assert env.episode_step == 0


def test_double_pendulum_energy_conserves():
    env = DoublePendulumEnv(start_upright=True)
    env.state = np.array([0, 0, 0.3, 0, -0.2, 0], dtype=np.float32)

    def energy():
        q = np.array([env.state[0], env.state[2], env.state[4]])
        qd = np.array([env.state[1], env.state[3], env.state[5]])
        return env._kinetic_energy(q, qd) + env._potential_energy(q)

    start = energy()
    for _ in range(200):
        env.state = env._physics_step(0.0)
    drift = abs(energy() - start) / abs(start)
    assert drift < 1e-3, f"energy drifted {drift:.4%} over 4 s"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {fn.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    raise SystemExit(1 if failures else 0)

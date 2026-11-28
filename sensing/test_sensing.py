"""Checks for sensing.py. Run with: pytest test_sensing.py"""
import numpy as np

from sensing import FAR, KalmanTracker, Perception

ROBOT = np.array([1.0, -2.0])
REL = np.array([[1.0, 0.0], [0.0, 2.0], [FAR, FAR]])
SEEN = np.array([True, True, False])


def test_no_error_changes_nothing():
    out, seen = Perception(3)(REL, SEEN, ROBOT)
    np.testing.assert_allclose(out, REL)
    np.testing.assert_array_equal(seen, SEEN)


def test_miss_rate_and_noise_size():
    p = Perception(1000, miss=0.3, noise=0.2, seed=1)
    rel = np.ones((1000, 2))
    out, seen = p(rel, np.ones(1000, bool), ROBOT)
    assert 0.65 < seen.mean() < 0.75
    assert 0.18 < (out[seen] - rel[seen]).std() < 0.22
    assert np.all(out[~seen] == FAR)


def test_same_seed_repeats_and_episodes_differ():
    def draw(episodes):
        p = Perception(3, noise=0.1, seed=5)
        for _ in range(episodes):
            p.reset()
        return p(REL, SEEN, ROBOT)[0]

    np.testing.assert_array_equal(draw(1), draw(1))
    assert not np.allclose(draw(1)[:2], draw(2)[:2])


def test_delay_returns_old_position_relative_to_current_robot():
    p = Perception(1, delay=2)
    for t in range(5):
        world = np.array([[float(t), 0.0]])
        robot = np.array([0.0, float(t)])
        out, _ = p(world - robot, [True], robot)
    np.testing.assert_allclose(out[0] + robot, [2.0, 0.0])


def test_tracker_coasts_then_drops():
    k = KalmanTracker(1, max_coast=2)
    for t in range(20):
        k.step(np.array([[0.25 * t, 0.0]]), [True])
    pos, alive = k.step(np.zeros((1, 2)), [False])
    assert alive[0] and abs(pos[0, 0] - 5.0) < 0.1
    k.step(np.zeros((1, 2)), [False])
    assert not k.step(np.zeros((1, 2)), [False])[1][0]


def test_tracker_reduces_noise():
    rng = np.random.default_rng(0)
    k = KalmanTracker(1, meas_std=0.2, accel_std=0.2)
    raw, filtered = [], []
    for t in range(400):
        truth = np.array([0.2 * t, 1.0])
        z = truth + rng.normal(0, 0.2, 2)
        est, _ = k.step(z[None], [True])
        if t > 20:
            raw.append(np.sum((z - truth) ** 2))
            filtered.append(np.sum((est[0] - truth) ** 2))
    assert np.mean(filtered) < 0.8 * np.mean(raw)


def test_tracker_compensates_delay_for_steady_walker():
    p = Perception(1, delay=2, track=True)
    for t in range(40):
        world = np.array([[0.25 * t, 0.0]])
        out, _ = p(world, [True], np.zeros(2))
    assert abs(out[0, 0] - world[0, 0]) < 0.05


def test_hooks_move_nobody_without_errors(monkeypatch):
    """Includes a person replaced after the observation, and one out of range."""
    import sys
    import types

    import run_sensing

    class Tensor(np.ndarray):
        cpu = lambda self: self
        numpy = lambda self: self.view(np.ndarray)
        repeat = lambda self, a, b: np.tile(self.view(np.ndarray), (a, b))

    def tensor(x, dtype=np.float32, device=None):
        return np.array(x, dtype=dtype).view(Tensor)

    class Wrapper:
        max_human_num = 3
        reset = lambda self: None
        process_obs_rew = lambda self, O, done, rews=0.0, infos=(): None

    class Env:
        def talk2Env(self, data):
            return [(h.px, h.py) for h in self.humans]

    for name, attrs in [
        ("torch", {"as_tensor": tensor}),
        ("crowd_sim.envs.crowd_sim_pred_real_gst", {"CrowdSimPredRealGST": Env}),
        ("rl.vec_env.vec_pretext_normalize", {"VecPretextNormalize": Wrapper}),
    ]:
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    run_sensing.install_hooks(dict(miss=0.0, noise=0.0, delay=0, track=False, seed=0))
    robot = np.array([1.234567, -2.345678])
    rel = np.array([[1.1, 0.3], [-0.7, 2.2], [FAR, FAR]], dtype=np.float32)
    O = {
        "spatial_edges": tensor(np.tile(rel, 6)[None]),
        "visible_masks": tensor([[True, True, False]], dtype=bool),
        "robot_node": tensor([[robot]]),
        "detected_human_num": tensor([[2]]),
    }
    wrapper = Wrapper()
    wrapper.reset()
    wrapper.process_obs_rew(O, np.zeros(1))

    now = [robot + rel[0], np.array([5.0, 5.0]), np.array([7.0, -7.0])]  # 2nd replaced
    env = Env()
    env.robot = types.SimpleNamespace(get_position=lambda: tuple(robot))
    env.humans = [types.SimpleNamespace(px=x, py=y) for x, y in now]
    np.testing.assert_array_equal(env.talk2Env(None), now)

"""Run GenSafeNav's own test.py with simulated sensing errors.

Copy this file and sensing.py into the GenSafeNav folder and run it from there.
The authors' files are not edited: two methods are wrapped at run time.

  python -u run_sensing.py --model Ours_GST --original          # untouched code
  python -u run_sensing.py --model Ours_GST                     # hooks on, no errors
  python -u run_sensing.py --model Ours_GST --miss 0.2 --track
"""
import argparse
import importlib
import sys

import numpy as np

from sensing import FAR, Perception


def install_hooks(perception_args):
    """Wrap the predictor input and the authors' uncertainty bookkeeping."""
    import torch
    from crowd_sim.envs.crowd_sim_pred_real_gst import CrowdSimPredRealGST
    from rl.vec_env.vec_pretext_normalize import VecPretextNormalize

    state = {"perception": None, "rel": None, "seen": None,
             "true_rel": None, "true_seen": None}
    original_reset = VecPretextNormalize.reset
    original_process = VecPretextNormalize.process_obs_rew
    original_talk = CrowdSimPredRealGST.talk2Env

    def reset(self):
        if state["perception"] is None:
            state["perception"] = Perception(self.max_human_num, **perception_args)
        state["perception"].reset()
        return original_reset(self)

    def process_obs_rew(self, O, done, rews=0.0, infos=()):
        p = state["perception"]
        if np.any(done):  # the env has already restarted: drop old history
            p.reset(new_episode=False)
        edges = O["spatial_edges"]  # (1, n, 12), rows ordered by person ID here
        rel = edges[0, :, :2].cpu().numpy().copy()  # copy: edges is overwritten below
        seen = O["visible_masks"][0].cpu().numpy().astype(bool)
        robot = O["robot_node"][0, 0, :2].cpu().numpy()
        new_rel, new_seen = p(rel, seen, robot)

        new = torch.as_tensor(new_rel, dtype=edges.dtype, device=edges.device)
        edges[0] = new.repeat(1, edges.shape[-1] // 2)
        O["visible_masks"][0] = torch.as_tensor(new_seen, device=O["visible_masks"].device)
        O["detected_human_num"][0] = max(int(new_seen.sum()), 1)

        state["rel"], state["seen"] = new_rel, new_seen
        state["true_rel"], state["true_seen"] = rel, seen
        return original_process(self, O, done, rews=rews, infos=infos)

    def talk2Env(self, data):
        """The authors' method matches rows to people using TRUE positions, and
        discards a match if they differ by 0.1 m. With noisy input that would
        silently switch off the uncertainty signal. So, for this call only, shift
        each person by that row's sensing error, then restore the truth.

        Shift, don't overwrite: the simulator can replace a person who reached
        their goal AFTER the observation was made. With no sensing error nothing
        must move, so the authors' behaviour stays exactly the same."""
        robot = np.array(self.robot.get_position())
        saved = [(h.px, h.py) for h in self.humans]
        try:
            for i, h in enumerate(self.humans):
                if state["seen"][i] and state["true_seen"][i]:
                    dx, dy = state["rel"][i] - state["true_rel"][i]
                    h.px, h.py = h.px + dx, h.py + dy
                elif state["seen"][i]:  # reported although not visible now
                    h.px, h.py = robot + state["rel"][i]
                elif state["true_seen"][i]:  # missed: sorts last, never matches
                    h.px, h.py = robot + np.array([FAR + 1.0, FAR])
            return original_talk(self, data)
        finally:
            for h, (px, py) in zip(self.humans, saved):
                h.px, h.py = px, py

    VecPretextNormalize.reset = reset
    VecPretextNormalize.process_obs_rew = process_obs_rew
    CrowdSimPredRealGST.talk2Env = talk2Env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder name in trained_models/")
    ap.add_argument("--miss", type=float, default=0.0, help="missed-detection probability")
    ap.add_argument("--noise", type=float, default=0.0, help="position noise std, metres")
    ap.add_argument("--delay", type=int, default=0, help="delay in 0.25 s steps")
    ap.add_argument("--track", action="store_true", help="use the Kalman tracker")
    ap.add_argument("--seed", type=int, default=42, help="scenario and noise seed")
    ap.add_argument("--episodes", type=int, default=250)
    ap.add_argument("--original", action="store_true", help="do not install any hooks")
    a = ap.parse_args()

    model_dir = f"trained_models/{a.model}"
    sys.path.insert(0, ".")
    sys.argv = ["test.py"]  # the authors' parsers must not see our options
    test = importlib.import_module("test")

    # Same scenarios for every model (their saved seeds differ: 42 and 425).
    arguments = importlib.import_module(f"trained_models.{a.model}.arguments")
    original_get_args = arguments.get_args

    def get_args():
        # test.py has already read --model_dir; this second parser would reject it.
        saved = sys.argv
        sys.argv = saved[:1]
        try:
            args = original_get_args()
        finally:
            sys.argv = saved
        args.seed = a.seed
        return args

    arguments.get_args = get_args

    original_evaluate = test.evaluate

    def evaluate(actor_critic, envs, n, device, test_size, *rest):
        if actor_critic is None:
            sys.exit("ORCA and Social Force are not supported (see SENSING.md).")
        return original_evaluate(actor_critic, envs, n, device, a.episodes, *rest)

    test.evaluate = evaluate

    if not a.original:
        install_hooks(dict(miss=a.miss, noise=a.noise, delay=a.delay,
                           track=a.track, seed=a.seed))
    elif a.miss or a.noise or a.delay or a.track:
        sys.exit("--original cannot be combined with errors or tracking.")

    print(f"SENSING {vars(a)}", flush=True)
    sys.argv = ["test.py", "--model_dir", model_dir]
    test.main()


if __name__ == "__main__":
    main()

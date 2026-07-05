"""Collect a dataset of episodes (obs, action) for world-model training.

We use an exploratory policy: mostly random, but biased towards moving forward
so that trajectories cover meaningful state changes (including reaching the
goal). Stored as fixed-length chunks for sequence training.
"""
import os
import numpy as np
from tqdm import trange

from envs import FullRGBMiniGrid, N_ACTIONS


def biased_action(rng):
    # 50% forward, 25% left, 25% right -> richer movement coverage
    r = rng.random()
    if r < 0.5:
        return 2
    return 0 if r < 0.75 else 1


def collect(env_id="MiniGrid-Empty-6x6-v0", n_episodes=600, max_steps=64,
            img_size=64, seed=0, out="../data/episodes.npz"):
    rng = np.random.default_rng(seed)
    env = FullRGBMiniGrid(env_id, img_size=img_size, max_steps=max_steps)
    all_obs, all_act, all_rew, all_len = [], [], [], []
    n_success = 0
    for ep in trange(n_episodes, desc="collect"):
        obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
        ep_obs = [obs]
        ep_act = [0]  # dummy previous action for the first frame
        ep_rew = [0.0]
        for t in range(max_steps):
            a = biased_action(rng)
            nobs, r, term, trunc, info = env.step(a)
            ep_obs.append(nobs)
            ep_act.append(a)
            ep_rew.append(r)
            if term or trunc:
                n_success += int(info.get("success", False))
                break
        # pad / truncate to max_steps+1
        L = len(ep_obs)
        obs_arr = np.zeros((max_steps + 1, img_size, img_size, 3), np.float32)
        act_arr = np.zeros((max_steps + 1,), np.int64)
        rew_arr = np.zeros((max_steps + 1,), np.float32)
        obs_arr[:L] = np.array(ep_obs)
        act_arr[:L] = np.array(ep_act)
        rew_arr[:L] = np.array(ep_rew)
        if L < max_steps + 1:  # repeat last frame (static) for padding
            obs_arr[L:] = ep_obs[-1]
        all_obs.append(obs_arr); all_act.append(act_arr)
        all_rew.append(rew_arr); all_len.append(L)
    env.close()
    obs = np.stack(all_obs); act = np.stack(all_act)
    rew = np.stack(all_rew); lens = np.array(all_len)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, obs=obs, act=act, rew=rew, lens=lens, env_id=env_id)
    print(f"saved {obs.shape} obs to {out}; mean ep len {lens.mean():.1f}; "
          f"success episodes {n_success}/{n_episodes}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--env_id", default="MiniGrid-Empty-6x6-v0")
    p.add_argument("--n_episodes", type=int, default=600)
    p.add_argument("--out", default="../data/episodes.npz")
    a = p.parse_args()
    collect(env_id=a.env_id, n_episodes=a.n_episodes, out=a.out)

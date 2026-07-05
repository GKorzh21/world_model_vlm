"""Sanity-check the world model: compare a REAL rollout against the model's
IMAGINED rollout under the same action sequence, starting from a few warmup
frames. Produces a side-by-side GIF and a static filmstrip PNG.
"""
import os, argparse
import numpy as np
import torch
import imageio.v2 as imageio
import matplotlib.pyplot as plt

from envs import FullRGBMiniGrid
from evaluate import load_wm, obs_to_tensor


@torch.no_grad()
def rollout_compare(model, env_id, seed, warmup=3, horizon=12, device="cuda"):
    env = FullRGBMiniGrid(env_id, max_steps=warmup + horizon + 2)
    obs, _ = env.reset(seed=seed)
    h, z = model.init_state(1, device)
    prev_a = 0
    # warmup: filter on real observations
    real_frames = [obs]
    for t in range(warmup):
        emb = model.encoder(obs_to_tensor(obs, device))
        a = torch.tensor([prev_a], device=device)
        h, prior, post = model.obs_step(h, z, a, emb)
        z = post.mean
        a_real = env.sample_action()
        obs, r, term, trunc, info = env.step(a_real)
        prev_a = a_real
        real_frames.append(obs)
        if term or trunc:
            break
    # now pick an action sequence and roll BOTH real env and imagination
    actions = [env.sample_action() for _ in range(horizon)]
    # real
    real_cont = []
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        real_cont.append(obs)
        if term or trunc:
            # pad with last
            while len(real_cont) < horizon:
                real_cont.append(obs)
            break
    # imagined
    act_t = torch.tensor(actions, device=device).unsqueeze(0)
    imag = model.imagine(h, z, act_t, decode=True)[0]  # (H,3,64,64)
    imag = imag.permute(0, 2, 3, 1).cpu().numpy()
    env.close()
    return np.stack(real_cont), imag


def main(args):
    device = "cuda"
    model = load_wm(args.ckpt, device)
    os.makedirs(args.out_dir, exist_ok=True)
    # filmstrip
    fig, axes = plt.subplots(2, args.horizon, figsize=(args.horizon * 1.0, 2.4))
    real, imag = rollout_compare(model, args.env_id, args.seed, args.warmup, args.horizon, device)
    for t in range(args.horizon):
        axes[0, t].imshow(real[t]); axes[0, t].axis("off")
        axes[1, t].imshow(np.clip(imag[t], 0, 1)); axes[1, t].axis("off")
        if t == 0:
            axes[0, t].set_ylabel("real", fontsize=8)
    axes[0, 0].set_title("REAL (top) vs IMAGINED (bottom) under same actions", loc="left", fontsize=9)
    plt.tight_layout()
    png = os.path.join(args.out_dir, "imagination_filmstrip.png")
    plt.savefig(png, dpi=120); plt.close()
    print("saved", png)
    # side-by-side gif
    combo = []
    for t in range(args.horizon):
        left = (real[t] * 255).astype(np.uint8)
        right = (np.clip(imag[t], 0, 1) * 255).astype(np.uint8)
        sep = np.ones((left.shape[0], 4, 3), np.uint8) * 255
        combo.append(np.concatenate([left, sep, right], axis=1))
    gif = os.path.join(args.out_dir, "imagination_compare.gif")
    imageio.mimsave(gif, combo, duration=0.3, loop=0)
    print("saved", gif)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="../checkpoints/rssm.pt")
    p.add_argument("--env_id", default="MiniGrid-Empty-6x6-v0")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--out_dir", default="../outputs")
    main(p.parse_args())

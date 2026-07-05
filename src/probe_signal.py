"""Decisive end-to-end probe: does the CLIP score of *imagined* frames track
real progress toward the goal?

Procedure: from many start states, warm up the latent on a few real frames,
then sample a random action sequence; (a) execute it in the REAL env and record
the true final agent->goal distance, (b) imagine it in the world model, decode,
and score the imagined rollout with CLIP. Correlate (b) vs -(a). Positive
correlation => the imagined-VLM objective is usable for planning.
"""
import sys, numpy as np, torch
from envs import FullRGBMiniGrid
from evaluate import load_wm, obs_to_tensor
from scorer import CLIPScorer


def spearman(a, b):
    ar = np.argsort(np.argsort(a)); br = np.argsort(np.argsort(b))
    return float(np.corrcoef(ar, br)[0, 1])


@torch.no_grad()
def probe(ckpt, env_id="MiniGrid-Empty-6x6-v0", n=200, warmup=2, horizon=10,
          device="cuda"):
    model = load_wm(ckpt, device)
    scorer = CLIPScorer(["a red triangle on a green square",
                         "a red triangle on a green tile",
                         "a red agent standing on the green square"],
                        ["a red triangle on gray floor",
                         "a red triangle on the empty gray floor",
                         "a red agent in an empty gray room"],
                        device=device, contrastive=True)
    scores, neg_dists = [], []
    rng = np.random.default_rng(0)
    for i in range(n):
        env = FullRGBMiniGrid(env_id, max_steps=warmup + horizon + 2)
        obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
        # goal pos
        grid = env.env.unwrapped.grid; goal = None
        for x in range(grid.width):
            for y in range(grid.height):
                c = grid.get(x, y)
                if c is not None and c.type == "goal":
                    goal = (x, y)
        h, z = model.init_state(1, device); prev_a = 0
        for _ in range(warmup):
            emb = model.encoder(obs_to_tensor(obs, device))
            a = torch.tensor([prev_a], device=device)
            h, prior, post = model.obs_step(h, z, a, emb); z = post.mean
            a_real = env.sample_action()
            obs, r, term, trunc, info = env.step(a_real); prev_a = a_real
            if term or trunc:
                break
        actions = [env.sample_action() for _ in range(horizon)]
        # imagine + CLIP
        act_t = torch.tensor(actions, device=device).unsqueeze(0)
        frames = model.imagine(h, z, act_t, decode=True)  # (1,H,3,64,64)
        s = scorer.score_rollout(frames).item()
        # real execution -> final distance
        for a in actions:
            obs, r, term, trunc, info = env.step(a)
            if term or trunc:
                break
        ap = env.env.unwrapped.agent_pos
        d = abs(ap[0] - goal[0]) + abs(ap[1] - goal[1])
        scores.append(s); neg_dists.append(-d)
        env.close()
    rho = spearman(scores, neg_dists)
    print(f"PROBE n={n} horizon={horizon}: spearman(imagined CLIP score, -true_final_dist) = {rho:+.3f}")
    return rho


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="../checkpoints/rssm.pt")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--horizon", type=int, default=10)
    a = p.parse_args()
    probe(a.ckpt, n=a.n, horizon=a.horizon)

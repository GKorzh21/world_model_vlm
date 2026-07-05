"""Evaluate the three methods on MiniGrid and report success rate / return.

Methods:
  random        : uniform random actions
  wm_novlm      : MPC in the world model, objective = predicted env reward
  wm_vlm        : MPC in the world model, objective = CLIP score of imagined frames

For the WM methods we keep a running latent state (h, z) that is updated with
each *real* observation (filtering), then plan H steps ahead, execute the first
action (receding-horizon MPC).
"""
import os, json, argparse, time
import numpy as np
import torch
import imageio.v2 as imageio

from envs import FullRGBMiniGrid
from rssm import RSSM
from planner import Planner
# Import the CLIP scorer (pulls transformers/scipy) BEFORE any torch.load / CUDA
# checkpoint load. On Windows the reverse order triggers an OpenMP/DLL conflict
# that hard-crashes the process (exit 127). Keep this import at module top.
from scorer import CLIPScorer


def load_wm(ckpt_path, device="cuda"):
    ck = torch.load(ckpt_path, map_location=device)
    cfg = ck["cfg"]
    m = RSSM(n_actions=cfg["n_actions"], deter_dim=cfg["deter"], stoch_dim=cfg["stoch"]).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def obs_to_tensor(obs, device):
    return torch.tensor(obs).permute(2, 0, 1).unsqueeze(0).float().to(device)  # (1,3,64,64)


class WMAgent:
    """Keeps a filtered latent state and plans with a given planner."""
    def __init__(self, model, planner, device="cuda"):
        self.m = model; self.planner = planner; self.device = device
        self.h = None; self.z = None; self.prev_a = 0

    def reset(self):
        self.h, self.z = self.m.init_state(1, self.device)
        self.prev_a = 0

    @torch.no_grad()
    def observe(self, obs):
        emb = self.m.encoder(obs_to_tensor(obs, self.device))
        a = torch.tensor([self.prev_a], device=self.device)
        h, prior, post = self.m.obs_step(self.h, self.z, a, emb)
        self.h, self.z = h, post.mean

    @torch.no_grad()
    def act(self):
        a, score = self.planner.plan(self.h, self.z)
        self.prev_a = a
        return a, score


class RewardPlanner(Planner):
    """MPC planner whose objective is the world-model-predicted environment
    reward summed (discounted) over the imagined horizon. Used for the
    no-VLM baseline: it reads the reward head directly from the latent, so it
    never needs to decode frames."""
    @torch.no_grad()
    def _eval(self, h, z, actions):
        B = actions.shape[0]
        h_b = h.expand(B, -1).contiguous(); z_b = z.expand(B, -1).contiguous()
        rews = self.model.imagine(h_b, z_b, actions, decode=False, predict_reward=True)
        # discounted sum favouring reaching reward sooner
        H = rews.shape[1]
        disc = (0.95 ** torch.arange(H, device=rews.device)).view(1, H)
        return (rews * disc).sum(dim=1)


def run_episode(env, agent, seed, max_steps, record=False):
    obs, _ = env.reset(seed=seed)
    if agent is not None:
        agent.reset(); agent.observe(obs)
    frames = [obs] if record else None
    total_r, success = 0.0, False
    for t in range(max_steps):
        if agent is None:
            a = env.sample_action()
        else:
            a, _ = agent.act()
        obs, r, term, trunc, info = env.step(a)
        if agent is not None:
            agent.observe(obs)
        total_r += r
        if record:
            frames.append(obs)
        if term or trunc:
            success = bool(info.get("success", False))
            break
    return {"success": success, "return": total_r, "steps": t + 1, "frames": frames}


def evaluate(args):
    device = "cuda"
    results = {}
    gif_saved = {}

    # objects
    model = scorer = None
    if args.method in ("wm_vlm", "wm_novlm"):
        model = load_wm(args.ckpt, device)
    if args.method == "wm_vlm":
        # Occlusion-aware goal: the diagnostic showed CLIP keys on *visible green*,
        # not on the spatial "agent ON green" relation. Reaching the goal makes the
        # agent occlude the green cell, so we score progress as "green no longer
        # visible". This flips a strong but wrongly-signed naive signal into a
        # strong POSITIVE one (imagined-frame Spearman vs -dist ~ +0.48 at H=3).
        goal = ["an empty gray room",
                "a red triangle on the empty gray floor",
                "no green square visible"]
        neg = ["a green goal square is clearly visible",
               "a bright green square",
               "a red triangle next to a green square"]
        scorer = CLIPScorer(goal, neg, model_name=args.clip_model,
                            device=device, contrastive=True)

    succ, rets, steps = [], [], []
    for ep in range(args.episodes):
        seed = args.seed_base + ep
        if args.method == "random":
            agent = None
        else:
            if args.method == "wm_vlm":
                obj = (lambda frames, states: scorer.score_rollout(frames))
                planner = Planner(model, obj, horizon=args.horizon, n_candidates=args.candidates,
                                  method=args.search, device=device)
            else:  # wm_novlm
                planner = RewardPlanner(model, None, horizon=args.horizon,
                                        n_candidates=args.candidates, method=args.search,
                                        device=device)
            agent = WMAgent(model, planner, device)
        env = FullRGBMiniGrid(args.env_id, max_steps=args.max_steps)
        rec = (ep < args.n_gifs)
        out = run_episode(env, agent, seed, args.max_steps, record=rec)
        env.close()
        succ.append(out["success"]); rets.append(out["return"]); steps.append(out["steps"])
        if rec and out["frames"] is not None:
            os.makedirs(args.gif_dir, exist_ok=True)
            path = os.path.join(args.gif_dir, f"{args.method}_ep{ep}_{'win' if out['success'] else 'fail'}.gif")
            imgs = [(f * 255).astype(np.uint8) for f in out["frames"]]
            imageio.mimsave(path, imgs, duration=0.2, loop=0)
        print(f"[{args.method}] ep{ep} seed{seed} success={out['success']} "
              f"return={out['return']:.3f} steps={out['steps']}")

    res = {"method": args.method, "episodes": args.episodes,
           "success_rate": float(np.mean(succ)),
           "mean_return": float(np.mean(rets)),
           "mean_steps": float(np.mean(steps)),
           "successes": int(np.sum(succ))}
    print("SUMMARY", json.dumps(res))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"result_{args.method}.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=["random", "wm_novlm", "wm_vlm"])
    p.add_argument("--env_id", default="MiniGrid-Empty-6x6-v0")
    p.add_argument("--ckpt", default="../checkpoints/rssm.pt")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--seed_base", type=int, default=1000)
    p.add_argument("--max_steps", type=int, default=64)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--candidates", type=int, default=400)
    p.add_argument("--search", default="cem", choices=["random", "cem"])
    p.add_argument("--clip_model", default="openai/clip-vit-base-patch32")
    p.add_argument("--goal_text", default="a red triangle on a green square")
    p.add_argument("--neg_text", default="a red triangle on gray floor")
    p.add_argument("--n_gifs", type=int, default=3)
    p.add_argument("--gif_dir", default="../outputs/gifs")
    p.add_argument("--out_dir", default="../outputs")
    args = p.parse_args()
    evaluate(args)

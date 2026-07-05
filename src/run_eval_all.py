"""Run all three methods over the same seeds and produce a comparison table +
bar chart. This is the main quantitative experiment for the report."""
import os, json, argparse, copy
import numpy as np
import matplotlib.pyplot as plt

from evaluate import evaluate

METHODS = ["random", "wm_novlm", "wm_vlm"]
LABELS = {"random": "Random", "wm_novlm": "WM-plan (no VLM)", "wm_vlm": "WM-plan + VLM"}


def main(args):
    base = argparse.Namespace(**vars(args))
    all_res = {}
    for m in METHODS:
        ns = copy.deepcopy(base)
        ns.method = m
        ns.n_gifs = args.n_gifs if m != "random" else 1
        # VLM scoring is the cost bottleneck (N x H CLIP encodes per step); use a
        # smaller candidate budget for it than for the cheap reward-head planner.
        if m == "wm_vlm":
            ns.candidates = args.vlm_candidates
        print(f"\n===== METHOD: {m} =====")
        all_res[m] = evaluate(ns)

    # save combined
    with open(os.path.join(args.out_dir, "results_all.json"), "w") as f:
        json.dump(all_res, f, indent=2)

    # bar chart: success rate + mean return
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    xs = np.arange(len(METHODS))
    sr = [all_res[m]["success_rate"] for m in METHODS]
    mr = [all_res[m]["mean_return"] for m in METHODS]
    ax[0].bar(xs, sr, color=["#888", "#4C72B0", "#C44E52"])
    ax[0].set_xticks(xs); ax[0].set_xticklabels([LABELS[m] for m in METHODS], rotation=15, fontsize=8)
    ax[0].set_ylabel("success rate"); ax[0].set_ylim(0, 1); ax[0].set_title("Success rate")
    for i, v in enumerate(sr): ax[0].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax[1].bar(xs, mr, color=["#888", "#4C72B0", "#C44E52"])
    ax[1].set_xticks(xs); ax[1].set_xticklabels([LABELS[m] for m in METHODS], rotation=15, fontsize=8)
    ax[1].set_ylabel("mean return"); ax[1].set_title("Mean return")
    for i, v in enumerate(mr): ax[1].text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
    plt.suptitle(f"{args.env_id}  |  {args.episodes} episodes  |  search={args.search}")
    plt.tight_layout()
    out = os.path.join(args.out_dir, "comparison.png")
    plt.savefig(out, dpi=130); plt.close()
    print("saved", out)

    # markdown table
    lines = ["| Method | Success rate | Mean return | Mean steps | Successes |",
             "|---|---|---|---|---|"]
    for m in METHODS:
        r = all_res[m]
        lines.append(f"| {LABELS[m]} | {r['success_rate']:.3f} | {r['mean_return']:.3f} "
                     f"| {r['mean_steps']:.1f} | {r['successes']}/{r['episodes']} |")
    tbl = "\n".join(lines)
    with open(os.path.join(args.out_dir, "results_table.md"), "w") as f:
        f.write(tbl + "\n")
    print("\n" + tbl)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env_id", default="MiniGrid-Empty-8x8-v0")
    p.add_argument("--ckpt", default="../checkpoints/rssm.pt")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--seed_base", type=int, default=1000)
    p.add_argument("--max_steps", type=int, default=64)
    p.add_argument("--horizon", type=int, default=12)
    p.add_argument("--candidates", type=int, default=300)
    p.add_argument("--vlm_candidates", type=int, default=150)
    p.add_argument("--search", default="random", choices=["random", "cem"])
    p.add_argument("--clip_model", default="openai/clip-vit-base-patch32")
    p.add_argument("--goal_text", default="a red triangle on a green square")
    p.add_argument("--neg_text", default="a red triangle on gray floor")
    p.add_argument("--n_gifs", type=int, default=3)
    p.add_argument("--gif_dir", default="../outputs/gifs")
    p.add_argument("--out_dir", default="../outputs")
    main(p.parse_args())

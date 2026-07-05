"""Render a self-contained PDF report (text + figures) with matplotlib.
Pulls metrics from outputs/results_all.json and figures from outputs/.
"""
import os, json, argparse, textwrap
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg

LABELS = {"random": "Random", "wm_novlm": "WM-plan (no VLM)", "wm_vlm": "WM-plan + VLM"}


def text_page(pdf, title, body, fontsize=10):
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.text(0.07, 0.95, title, fontsize=15, weight="bold", va="top")
    wrapped = []
    for para in body.split("\n"):
        if para.strip() == "":
            wrapped.append("")
        else:
            wrapped.extend(textwrap.wrap(para, width=95) or [""])
    fig.text(0.07, 0.90, "\n".join(wrapped), fontsize=fontsize, va="top", family="monospace")
    pdf.savefig(fig); plt.close(fig)


def image_page(pdf, title, img_paths, captions):
    n = len(img_paths)
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.96, title, fontsize=15, weight="bold", va="top")
    for i, (p, cap) in enumerate(zip(img_paths, captions)):
        ax = fig.add_subplot(n, 1, i + 1)
        if p and os.path.exists(p):
            ax.imshow(mpimg.imread(p)); ax.set_title(cap, fontsize=9)
        else:
            ax.text(0.5, 0.5, f"[missing: {p}]", ha="center")
        ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    pdf.savefig(fig); plt.close(fig)


def main(args):
    with open(os.path.join(args.out_dir, "results_all.json")) as f:
        res = json.load(f)
    diag = {}
    dp = os.path.join(args.out_dir, "diagnostics.json")
    if os.path.exists(dp):
        diag = json.load(open(dp))

    tbl = "Method              SuccessRate   MeanReturn   MeanSteps   Successes\n"
    tbl += "-" * 66 + "\n"
    for m in ["random", "wm_novlm", "wm_vlm"]:
        r = res[m]
        tbl += (f"{LABELS[m]:<18}  {r['success_rate']:>10.3f}   {r['mean_return']:>10.3f}"
                f"   {r['mean_steps']:>9.1f}   {r['successes']}/{r['episodes']}\n")

    diag_txt = ""
    if diag:
        diag_txt = ("\nCLIP signal diagnostics (Spearman of score vs -distance to goal):\n"
                    f"  real frames, best prompt (ViT-B/32) : {diag.get('clip_real_best','n/a')}\n"
                    f"  imagined frames, horizon sweep      : {diag.get('probe_sweep','n/a')}\n")

    pdf_path = os.path.join(args.out_dir, "REPORT.pdf")
    with PdfPages(pdf_path) as pdf:
        intro = (
            "Goal: control a MiniGrid agent by planning inside a learned world model "
            "(Dreamer-style RSSM) and scoring IMAGINED future frames with a pretrained "
            "VLM (CLIP) against a text goal. No task reward is given to the planner; the "
            "only goal signal is natural language.\n\n"
            "Environment: MiniGrid-Empty-8x8, fully-observable top-down RGB 64x64, "
            "actions {turn-left, turn-right, forward}, 64-step budget.\n\n"
            "World model: CNN encoder + RSSM (GRU deterministic state h-256 + stochastic "
            "z-32) + conv decoder + reward head. Trained on 1000 random episodes, 80 epochs, "
            "foreground-weighted reconstruction loss + KL.\n\n"
            "VLM scorer: CLIP ViT-B/32, contrastive cosine "
            "cos(img, goal_prompts) - cos(img, neg_prompts), prompt-ensembled, "
            "horizon-weighted mean over the imagined rollout.\n\n"
            "Planner: receding-horizon MPC (random shooting / CEM); plan, execute first "
            "action, re-plan. Horizon H=12 (the goal must be reachable within the "
            "imagination window).\n\n"
            "HEADLINE: Random 0% -> VLM-on-imagined-frames 17% -> latent reward head 50%. "
            "Both model-based planners beat random (the world model is good enough to plan "
            "in); the VLM signal is real but the weak link.\n\n"
            "=== QUANTITATIVE RESULTS ===\n\n" + tbl + diag_txt
        )
        text_page(pdf, "World-Model + VLM-Scorer agent  -  Report", intro, fontsize=10)

        image_page(pdf, "Results & world-model imagination",
                   [os.path.join(args.out_dir, "comparison.png"),
                    os.path.join(args.out_dir, "imagination_filmstrip.png")],
                   ["Success rate and mean return over evaluation episodes",
                    "Real (top) vs imagined (bottom) rollout under identical actions"])

        image_page(pdf, "Example episodes (visualization)",
                   [os.path.join(args.out_dir, "episode_wm_novlm_win.png"),
                    os.path.join(args.out_dir, "episode_wm_vlm.png")],
                   ["WM-planning (no VLM): agent reaches the green goal",
                    "WM-planning + VLM: CLIP-steered rollout (animated GIFs in outputs/gifs/)"])

        discussion = (
            "MAIN FAILURE MODES\n\n"
            "1) VLM-on-decoded-pixels is the weak link (VLM 17% vs reward head 50%). Two "
            "compounding causes: (a) CLIP is weak/ambiguous on abstract MiniGrid renders - the "
            "score-vs-distance correlation is small and its SIGN flips with the prompt wording "
            "(best real-frame Spearman ~ +0.25). CLIP keys on how much GREEN is visible, not on "
            "the spatial 'agent ON green' relation; reaching the goal occludes the green cell, "
            "so an occlusion-aware contrastive prompt is needed. (b) the decoder cannot render "
            "the small moving agent crisply in imagination (it fades / smears), so even a "
            "goal-reaching candidate only weakly occludes the green and CLIP ranks it above "
            "others only sometimes.\n\n"
            "2) Imagined-frame signal decays with horizon (occlusion prompt Spearman: H=2 +0.55, "
            "H=5 ~0, H=8 -0.13) as drift accumulates and the agent smears.\n\n"
            "3) Horizon-reachability coupling: any planner is blind until the goal enters the "
            "imagination window; at H<8 on the 8x8 start both WM planners look random, at H=12 "
            "they reach the goal. This is a planning-horizon issue, not a model-quality issue.\n\n"
            "4) The latent reward head reads the state directly and avoids the decoder/CLIP "
            "bottleneck - which is exactly why it is the natural fix (next).\n\n"
            "WHAT I WOULD TRY NEXT\n\n"
            "- Latent/patch-level scoring or distilling CLIP into a latent reward model, to "
            "bypass the decoder bottleneck and the vanishing-agent problem.\n"
            "- Stronger / lightly fine-tuned VLM on a handful of goal vs non-goal frames for a "
            "sharper, sign-stable signal.\n"
            "- Higher render resolution + agent-aware decoder loss for a crisp imagined agent.\n"
            "- Dreamer-style actor-critic trained on the CLIP reward inside imagination; CEM "
            "with action priors.\n"
            "- Harder tasks (DoorKey, multi-room) and relational goals ('agent next to the key')."
        )
        text_page(pdf, "Discussion", discussion, fontsize=10)
    print("saved", pdf_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="../outputs")
    main(p.parse_args())

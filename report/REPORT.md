# World-Model + VLM-Scorer agent — Report

**Task.** Build a demo combining a *world model* (Dreamer-style RSSM) with a
*VLM-based scorer* (CLIP) to control an agent in a simple environment. The agent
plans by imagining future frames in a learned world model and scoring those
**imagined future frames** with CLIP against a text goal. Compare against
(1) random and (2) world-model planning without the VLM.

## 1. Setup
- **Environment:** `MiniGrid-Empty-8x8-v0`, fully-observable top-down RGB render
  at 64×64. Actions reduced to {turn-left, turn-right, forward}. 64-step budget.
  Success = the agent steps onto the green goal cell.
- **World model (RSSM / PlaNet-style):** CNN encoder → deterministic GRU state
  `h` (256-d) + stochastic `z` (32-d) → conv decoder + **reward head**. Trained
  on 1000 random/biased episodes (220 reaching the goal), 80 epochs,
  **foreground-weighted** reconstruction loss + KL. ~3.9M params.
- **VLM scorer:** CLIP ViT-B/32, contrastive `cos(img, goal) − cos(img, neg)`,
  prompt-ensembled, horizon-weighted mean over the imagined rollout. Scoring is
  applied to **imagined future frames**, not the current observation.
- **Planner:** receding-horizon MPC (random shooting; CEM also implemented).
  Plan → execute first action → re-plan. Horizon H = 12.

## 2. Quantitative results
`MiniGrid-Empty-8x8`, 12 episodes, seeds 1000–1011, random shooting, H=12,
candidates 300 (reward head) / 100 (VLM).

| Method | Success rate | Mean return | Mean steps | Successes |
|---|---|---|---|---|
| Random | 0.00 | 0.000 | 64.0 | 0/12 |
| WM-plan (no VLM, reward head) | 0.50 | 0.263 | 48.8 | 6/12 |
| WM-plan + VLM (CLIP on imagined frames) | 0.17 | 0.059 | 61.0 | 2/12 |

![comparison](../outputs/comparison.png)

Example successful trajectory (WM-planning, no VLM) — agent walks from the
top-left start to the green goal:

![episode](../outputs/episode_wm_novlm_win.png)

Animated GIFs for all three methods (win/fail) are in `outputs/gifs/`, and a
real-vs-imagined rollout GIF in `outputs/imagination_compare.gif`.

**Headline (12 episodes, seeds 1000–1011):** Random 0% → **VLM-on-imagined-frames
17%** → **latent reward head 50%**. Two clear conclusions: (1) the learned world
model is good enough to plan in — both model-based planners beat random; (2) the
**VLM signal works but is the weak link**: scoring decoded imagined frames with
CLIP gives a real, above-random bias toward the goal, yet is far below the latent
reward head because of the decoder/CLIP bottleneck analysed below.

## 3. Key diagnostics (why, not just what)

**3.1 CLIP barely sees the goal on abstract MiniGrid tiles.** Spearman
correlation between CLIP score and the true agent→goal distance over 3000 real
frames is weak and *prompt-sign-unstable*: ViT-B/32 "on a green square" vs "on
gray floor" gives ρ≈+0.25, while "on the green goal" vs "empty room" gives
ρ≈−0.38. ViT-L/14 is no better. **Insight:** CLIP keys on *how much green is
visible*, not on the spatial "agent ON green" relation. Reaching the goal
*occludes* the green cell, so an occlusion-aware contrastive prompt flips the
sign to a strong positive (imagined-frame ρ≈+0.55 at H=2).

**3.2 The imagined agent is not crisp.** Under pixel reconstruction the small
moving agent either fades (plain MSE) or smears across cells
(foreground-weighted) — the transition cannot localise the agent precisely many
steps ahead (see `outputs/imagination_filmstrip.png`: goal sharp, agent diffuse).
The imagined-frame CLIP signal therefore decays with horizon
(H=2 ρ≈+0.55, H=5 ≈0, H=8 ≈−0.13).

**3.3 Horizon controls whether the goal is *reachable in imagination*.** With a
short horizon the goal never enters the planning window from the 8×8 start, so
both WM planners look random. At H=12 the latent reward-head planner finds
goal-reaching action sequences reliably (50%). The VLM planner also improves over
random (17%) but much less, because even when a candidate reaches the goal the
*smeared* imagined agent only weakly occludes the green cell, so CLIP ranks
goal-reaching candidates above others only some of the time. The latent reward
head reads the state directly and avoids this decoder/CLIP bottleneck.

## 4. Discussion

### Main failure modes
1. **VLM-on-decoded-pixels is the bottleneck.** Two compounding weaknesses: CLIP
   is weak/ambiguous on abstract MiniGrid renders (§3.1), and the decoder cannot
   render the small agent crisply in imagination (§3.2). Together they make the
   imagined-frame score *noisy but not useless*: VLM planning beats random (17%
   vs 0%) yet stays far below the latent reward head (50%).
2. **Compounding model error** over the horizon further degrades both the decoded
   frames and the score.
3. **Sparse reward / horizon coupling.** Any planner is blind until the goal
   enters the imagination window; this is a planning-horizon issue, not a model
   issue.

### What I would try next
- **Score in latent/feature space** or distill CLIP into a latent reward model,
  bypassing the decoder and the vanishing-agent problem (this is exactly what the
  reward head does, and it works — so a *learned* CLIP-in-latent reward is the
  natural next step).
- **Stronger / lightly fine-tuned VLM** on a handful of goal vs non-goal frames
  for a sharper, sign-stable signal.
- **Higher render resolution + agent-aware decoder loss** for a crisp imagined
  agent.
- **Dreamer-style actor-critic** trained on the (latent) CLIP reward inside
  imagination; **CEM with action priors** for cheaper planning.
- Harder tasks (`DoorKey`, multi-room) and relational goals ("agent next to the
  key").

## 5. Reproduce
See `README.md`. Key commands:
```
python collect.py   --env_id MiniGrid-Empty-8x8-v0 --n_episodes 1000
python train_wm.py  --epochs 80 --deter 256
python viz_imagination.py --env_id MiniGrid-Empty-8x8-v0   # WM sanity check
python run_eval_all.py --env_id MiniGrid-Empty-8x8-v0 --episodes 20 --horizon 12
```

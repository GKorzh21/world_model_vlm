# World-Model + VLM-Scorer agent (Dreamer-style RSSM + CLIP planning)

Demo project: control an agent in a simple environment (MiniGrid) by **planning
inside a learned world model** and scoring **imagined future frames** with a
**pretrained VLM (CLIP)** against a text goal — no task reward is given to the
planner; the only goal signal is the natural-language objective.

```
real obs ──► RSSM encoder ──► filtered latent (h,z)
                                   │
                MPC planner ◄──────┘   sample N action sequences (CEM / random shooting)
                     │
                     ▼
        RSSM.imagine (prior rollout, H steps) ──► decode ──► imagined frames
                     │                                            │
                     │                                            ▼
                     └──────────── objective ◄──── CLIP score(frame, goal_text)
                     │
                     ▼  pick best sequence, execute FIRST action, repeat (receding horizon)
```

## Method
1. **Environment** — `MiniGrid-Empty-8x8`. Observation is a **fully-observable
   top-down RGB render** at 64×64, so a VLM can judge the spatial relation
   "agent at the green goal". Actions reduced to {turn-left, turn-right,
   forward}. Planning horizon H=12 (the goal must be reachable *within the
   imagination window*).
2. **World model (RSSM / PlaNet-style)** — CNN encoder, recurrent state-space
   model (deterministic GRU state `h` + stochastic `z`), conv decoder, and a
   reward head. Trained on ~800 random episodes with a **foreground-weighted
   reconstruction loss** (saturated agent/goal pixels upweighted) + KL.
3. **VLM scorer** — CLIP (ViT-B/32). Score of a frame = contrastive cosine
   `cos(img, goal_text) − cos(img, neg_text)`. Rollout score = horizon-weighted
   mean over imagined frames. **Scoring is applied to the imagined future
   frames of the rollout, not to the current observation.**
4. **Planner (MPC)** — random shooting and CEM over per-step categorical action
   distributions; execute first action, re-plan each step.

## Baselines
- **Random** policy.
- **WM-planning without VLM** — same MPC machinery, objective = world-model
  predicted *environment* reward (latent reward head), no VLM.
- **WM-planning + VLM** — objective = CLIP score of imagined (decoded) frames.

## Headline result
Planning in the learned world model with the **latent reward head clearly beats
random** (the world model is good enough to plan in). Swapping that objective for
a **CLIP score of decoded imagined frames collapses to ~random**, because CLIP is
weak on abstract MiniGrid tiles *and* the decoder cannot render the small agent
crisply in imagination. See `report/REPORT.md`.

## Repo layout
```
src/
  envs.py             MiniGrid full-RGB wrapper (3 nav actions)
  collect.py          random/biased episode collection -> data/episodes.npz
  rssm.py             RSSM world model (encoder/rssm/decoder/reward + imagine)
  train_wm.py         world-model training
  scorer.py           CLIPScorer (contrastive frame/rollout scoring)
  planner.py          random-shooting + CEM MPC; RewardPlanner in evaluate.py
  evaluate.py         run one method over many seeds (success rate / return / GIFs)
  run_eval_all.py     run all 3 methods + comparison chart + table
  viz_imagination.py  real-vs-imagined rollout filmstrip/GIF (WM sanity check)
outputs/              metrics json, comparison.png, gifs/, filmstrips
checkpoints/rssm.pt   trained world model
report/REPORT.md      write-up (results, failure modes, future work)
```

## Reproduce
```bash
# env: conda env with torch(cu121), gymnasium, minigrid, transformers, imageio, matplotlib
python collect.py --n_episodes 800 --out ../data/episodes.npz
python train_wm.py --epochs 80 --deter 256 --out ../checkpoints/rssm.pt
python viz_imagination.py --seed 7          # WM sanity check
python run_eval_all.py --episodes 30 --search cem --candidates 400 --horizon 12
```

See `report/REPORT.md` for results, failure modes and future work.

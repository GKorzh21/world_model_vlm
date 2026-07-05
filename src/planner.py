"""MPC planners over the learned world model.

A planner is given the current latent state (h, z) and must return the first
action of the best imagined action sequence. The *objective* used to rank
sequences is pluggable:

  - VLM objective: decode imagined frames -> CLIPScorer.score_rollout
  - reward objective (no VLM): RSSM reward head summed over the horizon

Two search strategies:
  - random shooting
  - CEM (cross-entropy method) over per-step categorical action distributions
"""
import torch
import torch.nn.functional as F


class Planner:
    def __init__(self, model, objective, horizon=12, n_candidates=400,
                 method="cem", cem_iters=4, cem_elite=0.1, device="cuda"):
        """objective: callable(frames01[B,H,3,Hh,Ww], states) -> (B,) scores.
        Higher is better. Either argument may be ignored by the objective."""
        self.model = model
        self.objective = objective
        self.H = horizon
        self.N = n_candidates
        self.method = method
        self.cem_iters = cem_iters
        self.cem_elite = cem_elite
        self.n_actions = model.n_actions
        self.device = device

    def _eval(self, h, z, actions):
        """actions: (N,H) int. Returns (N,) objective scores."""
        B = actions.shape[0]
        h_b = h.expand(B, -1).contiguous()
        z_b = z.expand(B, -1).contiguous()
        frames = self.model.imagine(h_b, z_b, actions, decode=True)  # (N,H,3,64,64)
        return self.objective(frames, None)

    @torch.no_grad()
    def plan(self, h, z):
        if self.method == "random":
            return self._plan_random(h, z)
        return self._plan_cem(h, z)

    @torch.no_grad()
    def _plan_random(self, h, z):
        actions = torch.randint(0, self.n_actions, (self.N, self.H), device=self.device)
        scores = self._eval(h, z, actions)
        best = actions[scores.argmax()]
        return int(best[0].item()), scores.max().item()

    @torch.no_grad()
    def _plan_cem(self, h, z):
        # per-step categorical logits, start uniform
        logits = torch.zeros(self.H, self.n_actions, device=self.device)
        n_elite = max(2, int(self.N * self.cem_elite))
        best_action0, best_score = None, -1e9
        for it in range(self.cem_iters):
            probs = F.softmax(logits, dim=-1)               # (H,A)
            dist = torch.distributions.Categorical(probs=probs)
            actions = dist.sample((self.N,))                # (N,H)
            scores = self._eval(h, z, actions)
            top = scores.topk(n_elite).indices
            elite = actions[top]                            # (n_elite,H)
            if scores.max() > best_score:
                best_score = scores.max().item()
                best_action0 = int(actions[scores.argmax()][0].item())
            # refit categorical to elite counts (with smoothing)
            onehot = F.one_hot(elite, self.n_actions).float().sum(0)  # (H,A)
            probs_new = (onehot + 0.5)
            probs_new = probs_new / probs_new.sum(-1, keepdim=True)
            logits = torch.log(probs_new + 1e-8)
        return best_action0, best_score

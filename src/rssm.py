"""Compact RSSM world model in the style of PlaNet / Dreamer.

State = (h, z):
  h : deterministic recurrent state (GRU)
  z : stochastic state (diagonal Gaussian)

Components:
  encoder : image (3x64x64) -> embedding
  rssm    : (h_{t-1}, z_{t-1}, a_{t-1}) -> h_t ; prior(z_t|h_t) ; post(z_t|h_t,emb_t)
  decoder : (h_t, z_t) -> reconstructed image

Training objective (per step): reconstruction MSE + beta * KL(post || prior).
The decoder lets us turn *imagined* latent rollouts into RGB frames, which are
then scored by a VLM.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence


class Encoder(nn.Module):
    def __init__(self, emb_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),    # 64 -> 32
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),   # 32 -> 16
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),  # 16 -> 8
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(), # 8 -> 4
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, emb_dim), nn.ReLU(),
        )

    def forward(self, x):  # x: (B,3,64,64)
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.fc = nn.Linear(feat_dim, 256 * 4 * 4)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),  # 4 -> 8
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),   # 8 -> 16
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),    # 16 -> 32
            nn.ConvTranspose2d(32, 3, 4, 2, 1),                # 32 -> 64
        )

    def forward(self, feat):  # feat: (B, feat_dim)
        x = self.fc(feat).view(-1, 256, 4, 4)
        return torch.sigmoid(self.net(x))  # (B,3,64,64) in [0,1]


class RSSM(nn.Module):
    def __init__(self, n_actions, deter_dim=200, stoch_dim=32, hidden=200,
                 emb_dim=256, min_std=0.1, fg_weight=8.0):
        super().__init__()
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.n_actions = n_actions
        self.min_std = min_std
        self.fg_weight = fg_weight

        self.encoder = Encoder(emb_dim)
        self.decoder = Decoder(deter_dim + stoch_dim)

        # (z_{t-1}, a_{t-1}) -> input to GRU
        self.fc_input = nn.Sequential(
            nn.Linear(stoch_dim + n_actions, hidden), nn.ReLU())
        self.gru = nn.GRUCell(hidden, deter_dim)
        # prior: h_t -> z_t params
        self.fc_prior = nn.Sequential(
            nn.Linear(deter_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * stoch_dim))
        # posterior: (h_t, emb_t) -> z_t params
        self.fc_post = nn.Sequential(
            nn.Linear(deter_dim + emb_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * stoch_dim))
        # reward head: feat -> scalar predicted env reward (for no-VLM baseline)
        self.reward_head = nn.Sequential(
            nn.Linear(deter_dim + stoch_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    # --- helpers ---
    def _dist(self, params):
        mean, std = params.chunk(2, dim=-1)
        std = F.softplus(std) + self.min_std
        return Normal(mean, std)

    def init_state(self, batch, device):
        return (torch.zeros(batch, self.deter_dim, device=device),
                torch.zeros(batch, self.stoch_dim, device=device))

    def onehot(self, a):
        if a.dim() == 1:
            a = F.one_hot(a.long(), self.n_actions).float()
        return a

    def img_step(self, h, z, a):
        """Deterministic + prior transition (used for imagination)."""
        a = self.onehot(a)
        x = self.fc_input(torch.cat([z, a], dim=-1))
        h = self.gru(x, h)
        prior = self._dist(self.fc_prior(h))
        return h, prior

    def obs_step(self, h, z, a, emb):
        """One filtering step with an observation embedding."""
        h, prior = self.img_step(h, z, a)
        post = self._dist(self.fc_post(torch.cat([h, emb], dim=-1)))
        return h, prior, post

    def feat(self, h, z):
        return torch.cat([h, z], dim=-1)

    def decode(self, h, z):
        return self.decoder(self.feat(h, z))

    def predict_reward(self, h, z):
        return self.reward_head(self.feat(h, z)).squeeze(-1)

    # --- training rollout over a sequence ---
    def observe(self, obs_seq, act_seq, rew_seq=None):
        """obs_seq: (B,T,3,64,64), act_seq: (B,T) actions taken BEFORE each obs
        (act_seq[:,0] is a dummy/previous action). rew_seq: (B,T) env reward at
        each step (optional). Returns dict of tensors."""
        B, T = obs_seq.shape[:2]
        device = obs_seq.device
        emb = self.encoder(obs_seq.reshape(B * T, *obs_seq.shape[2:])).view(B, T, -1)

        h, z = self.init_state(B, device)
        recons, rew_preds = [], []
        kl_total = 0.0
        for t in range(T):
            a = act_seq[:, t]
            h, prior, post = self.obs_step(h, z, a, emb[:, t])
            z = post.rsample()
            kl_total = kl_total + kl_divergence(post, prior).sum(-1).mean()
            recons.append(self.decode(h, z))
            rew_preds.append(self.predict_reward(h, z))
        recon = torch.stack(recons, dim=1)
        kl = kl_total / T
        # foreground-weighted reconstruction: upweight saturated (colorful)
        # pixels so the small red agent / green goal are not washed out by the
        # large gray background under plain MSE.
        sat = obs_seq.max(dim=2, keepdim=True).values - obs_seq.min(dim=2, keepdim=True).values
        w = 1.0 + self.fg_weight * sat  # (B,T,1,H,W)
        recon_loss = (w * (recon - obs_seq) ** 2).mean()
        rew_loss = torch.tensor(0.0, device=device)
        if rew_seq is not None:
            rew_pred = torch.stack(rew_preds, dim=1)
            rew_loss = F.mse_loss(rew_pred, rew_seq.float())
        return {"recon": recon, "recon_loss": recon_loss, "kl": kl,
                "rew_loss": rew_loss, "h": h, "z": z}

    @torch.no_grad()
    def imagine(self, h, z, action_seq, decode=True, predict_reward=False):
        """Roll the prior forward under a given action sequence.
        h,z: (B,deter)/(B,stoch) start state. action_seq: (B,H) int actions.
        Returns frames (B,H,3,64,64) if decode, and/or rewards (B,H)."""
        B, H = action_seq.shape
        frames, rewards = [], []
        for t in range(H):
            h, prior = self.img_step(h, z, action_seq[:, t])
            z = prior.mean  # deterministic imagination (use mean of prior)
            if decode:
                frames.append(self.decode(h, z))
            if predict_reward:
                rewards.append(self.predict_reward(h, z))
        out = []
        if decode:
            out.append(torch.stack(frames, dim=1))
        if predict_reward:
            out.append(torch.stack(rewards, dim=1))
        if len(out) == 1:
            return out[0]
        return tuple(out)

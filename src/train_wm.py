"""Train the RSSM world model on collected episodes."""
import os, time, argparse
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from rssm import RSSM


class SeqDataset(Dataset):
    def __init__(self, path, seq_len=32):
        d = np.load(path, allow_pickle=True)
        self.obs = d["obs"]            # (N, T+1, H, W, 3) float32 [0,1]
        self.act = d["act"]            # (N, T+1) int64
        self.rew = d["rew"]            # (N, T+1) float32
        self.seq_len = seq_len
        self.T = self.obs.shape[1]

    def __len__(self):
        return self.obs.shape[0]

    def __getitem__(self, i):
        start = np.random.randint(0, self.T - self.seq_len + 1)
        o = self.obs[i, start:start + self.seq_len]          # (L,H,W,3)
        a = self.act[i, start:start + self.seq_len]          # (L,)
        r = self.rew[i, start:start + self.seq_len]          # (L,)
        o = torch.tensor(o).permute(0, 3, 1, 2).contiguous() # (L,3,H,W)
        return o, torch.tensor(a), torch.tensor(r)


def train(args):
    device = "cuda"
    ds = SeqDataset(args.data, seq_len=args.seq_len)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    n_actions = 3
    model = RSSM(n_actions=n_actions, deter_dim=args.deter, stoch_dim=args.stoch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        for o, a, r in dl:
            o, a, r = o.to(device), a.to(device), r.to(device)
            out = model.observe(o, a, r)
            loss = out["recon_loss"] + args.beta * out["kl"] + args.rew_w * out["rew_loss"]
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            opt.step()
            step += 1
            if step % args.log_every == 0:
                print(f"ep{epoch} step{step} loss{loss.item():.4f} "
                      f"recon{out['recon_loss'].item():.4f} kl{out['kl'].item():.3f} "
                      f"rew{out['rew_loss'].item():.4f} ({(time.time()-t0):.0f}s)")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model": model.state_dict(),
                "cfg": {"deter": args.deter, "stoch": args.stoch, "n_actions": n_actions}},
               args.out)
    print("saved", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="../data/episodes.npz")
    p.add_argument("--out", default="../checkpoints/rssm.pt")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=32)
    p.add_argument("--deter", type=int, default=200)
    p.add_argument("--stoch", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--rew_w", type=float, default=10.0)
    p.add_argument("--log_every", type=int, default=50)
    train(p.parse_args())

"""Turn an episode GIF into a static filmstrip PNG (evenly sampled frames)
for embedding in the report as a 'screenshot' of the agent trajectory."""
import argparse
import numpy as np
import imageio.v2 as imageio
import matplotlib.pyplot as plt


def main(args):
    frames = imageio.mimread(args.gif)
    n = len(frames)
    k = min(args.n, n)
    idx = np.linspace(0, n - 1, k).round().astype(int)
    fig, axes = plt.subplots(1, k, figsize=(k * 1.1, 1.5))
    if k == 1:
        axes = [axes]
    for ax, i in zip(axes, idx):
        ax.imshow(frames[i]); ax.axis("off")
        ax.set_title(f"t={i}", fontsize=7)
    plt.suptitle(args.title, fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    plt.savefig(args.out, dpi=130); plt.close()
    print("saved", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gif", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--title", default="")
    main(p.parse_args())

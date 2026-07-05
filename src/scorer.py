"""VLM-based scorer: turns an (imagined) RGB frame into a single number that
measures how well it matches a text goal, using a pretrained CLIP model.

Score for a frame given goal text g and (optional) negative text n:
    score = cos(img_emb, g_emb)                      (absolute)
    score = cos(img_emb, g_emb) - cos(img_emb, n_emb) (contrastive, default)

The contrastive form removes the large constant offset CLIP assigns to any
MiniGrid frame and keeps only the goal-relevant component, which is what makes
the otherwise weak signal usable for ranking candidate rollouts.

Embeddings are built directly from vision_model/text_model + projection heads
for stability across transformers versions.
"""
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

# CLIP normalization constants (so we can feed [0,1] tensors directly, no PIL)
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


class CLIPScorer:
    def __init__(self, goal_text, neg_text=None, model_name="openai/clip-vit-base-patch32",
                 device="cuda", contrastive=True):
        self.device = device
        self.contrastive = contrastive and (neg_text is not None)
        self.model = CLIPModel.from_pretrained(model_name, use_safetensors=True).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_name)
        self.mean = CLIP_MEAN.to(device)
        self.std = CLIP_STD.to(device)
        self.goal_text = goal_text
        self.neg_text = neg_text
        self._g = self._embed_text(goal_text)
        self._n = self._embed_text(neg_text) if self.contrastive else None

    @torch.no_grad()
    def _embed_text(self, text):
        # text may be a single string or a list of paraphrases (prompt ensemble);
        # we average the normalized embeddings and renormalize for a more stable,
        # less prompt-sensitive direction.
        texts = [text] if isinstance(text, str) else list(text)
        inp = self.proc(text=texts, return_tensors="pt", padding=True).to(self.device)
        out = self.model.text_model(input_ids=inp["input_ids"],
                                    attention_mask=inp.get("attention_mask"))
        emb = self.model.text_projection(out.pooler_output)
        emb = F.normalize(emb, dim=-1).mean(0, keepdim=True)
        return F.normalize(emb, dim=-1)  # (1, D)

    @torch.no_grad()
    def _embed_images(self, imgs01):
        """imgs01: (B,3,H,W) in [0,1] on any device. Resizes to 224 + normalizes."""
        x = imgs01.to(self.device).float()
        x = F.interpolate(x, size=224, mode="bicubic", align_corners=False)
        x = (x - self.mean) / self.std
        out = self.model.vision_model(pixel_values=x)
        emb = self.model.visual_projection(out.pooler_output)
        return F.normalize(emb, dim=-1)  # (B, D)

    @torch.no_grad()
    def score_frames(self, imgs01):
        """imgs01: (B,3,H,W) in [0,1]. Returns (B,) score tensor on self.device."""
        ie = self._embed_images(imgs01)
        s = ie @ self._g.T  # (B,1)
        s = s.squeeze(-1)
        if self.contrastive:
            s = s - (ie @ self._n.T).squeeze(-1)
        return s

    @torch.no_grad()
    def score_rollout(self, frames01, weights=None):
        """frames01: (B,H,3,Hh,Ww) imagined rollout. Returns (B,) aggregated score.
        Aggregation: weighted mean over the horizon (later frames weighted more)."""
        B, H = frames01.shape[:2]
        flat = frames01.reshape(B * H, *frames01.shape[2:])
        s = self.score_frames(flat).view(B, H)
        if weights is None:
            weights = torch.linspace(0.5, 1.5, H, device=s.device)
        weights = weights / weights.sum()
        return (s * weights).sum(dim=1)

"""Compact ACT (action chunking transformer) for shelve_item: model, policy wrapper with temporal ensembling, and training.

Train (cwd = the oopsieverse repo; single process, one GPU):
  PYTHONNOUSERSITE=1 ../venv/bin/python /home/corey/wksp/stable_lyap_filters/eval/oopsie/act.py --steps 20000
Inputs: two 128x128 RGB cameras (shelve_item_left, robot0_eye_in_hand) + proprio (eef pos 3, eef quat 4, gripper qpos 2).
Output: a chunk of K = 20 actions (1 s at 20 Hz), L1 loss; optional CVAE (--kl > 0).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = "/home/corey/wksp/oopsieverse/shelve"
CAM_KEYS = ("left", "hand")
OBS_KEYS = ("shelve_item_left_image", "robot0_eye_in_hand_image")
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ACT(nn.Module):
    def __init__(self, chunk=20, adim=7, pdim=9, d=256, heads=8, enc_layers=4, dec_layers=4, ff=1024, zdim=32, cvae=False, n_cam=2, dropout=0.1):
        super().__init__()
        import torchvision
        self.chunk, self.adim, self.zdim, self.cvae = chunk, adim, zdim, cvae
        self.backbones = nn.ModuleList()
        for _ in range(n_cam):
            r = torchvision.models.resnet18(weights="IMAGENET1K_V1")
            self.backbones.append(nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3))   # stride 16: 128 px -> 8x8x256
        self.proj = nn.ModuleList([nn.Conv2d(256, d, 1) for _ in range(n_cam)])
        self.n_tok = 64
        self.img_pos = nn.Parameter(torch.randn(n_cam, self.n_tok, d) * 0.02)
        self.prop_in = nn.Linear(pdim, d)
        self.z_in = nn.Linear(zdim, d)
        self.extra_pos = nn.Parameter(torch.randn(2, d) * 0.02)
        layer = lambda cls: cls(d, heads, ff, dropout, batch_first=True, norm_first=True)  # noqa: E731
        self.encoder = nn.TransformerEncoder(layer(nn.TransformerEncoderLayer), enc_layers, norm=nn.LayerNorm(d))
        self.decoder = nn.TransformerDecoder(layer(nn.TransformerDecoderLayer), dec_layers, norm=nn.LayerNorm(d))
        self.query = nn.Parameter(torch.randn(chunk, d) * 0.02)
        self.head = nn.Linear(d, adim)
        if cvae:   # style encoder: [cls, proprio, action chunk] -> (mu, logvar)
            self.s_cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.s_prop, self.s_act = nn.Linear(pdim, d), nn.Linear(adim, d)
            self.s_pos = nn.Parameter(torch.randn(chunk + 2, d) * 0.02)
            self.s_enc = nn.TransformerEncoder(layer(nn.TransformerEncoderLayer), 2, norm=nn.LayerNorm(d))
            self.s_out = nn.Linear(d, 2 * zdim)

    def forward(self, imgs, prop, actions=None):
        """imgs: (B, n_cam, 3, H, W) normalised; prop: (B, pdim) normalised; actions (B, K, adim) normalised (training with CVAE only)."""
        B = prop.shape[0]
        mu = logvar = None
        if self.cvae and actions is not None:
            x = torch.cat([self.s_cls.expand(B, -1, -1), self.s_prop(prop)[:, None], self.s_act(actions)], 1) + self.s_pos
            mu, logvar = self.s_out(self.s_enc(x)[:, 0]).chunk(2, -1)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        else:
            z = torch.zeros(B, self.zdim, device=prop.device, dtype=prop.dtype)
        toks = []
        for i, (bb, pr) in enumerate(zip(self.backbones, self.proj)):
            f = pr(bb(imgs[:, i]))                                       # (B, d, 8, 8)
            toks.append(f.flatten(2).transpose(1, 2) + self.img_pos[i])
        extra = torch.stack([self.prop_in(prop), self.z_in(z)], 1) + self.extra_pos
        mem = self.encoder(torch.cat(toks + [extra], 1))
        out = self.decoder(self.query.expand(B, -1, -1), mem)
        return self.head(out), mu, logvar


def prep_images(u8, device, train=False, pad=6):
    """u8: (B, n_cam, H, W, 3) uint8 tensor -> (B, n_cam, 3, H, W) normalised float; random-shift augmentation when training."""
    x = u8.to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float() / 255.0
    B, C = x.shape[:2]
    if train:
        H, W = x.shape[-2:]
        x = F.pad(x.flatten(0, 1), (pad,) * 4, mode="replicate")
        ox, oy = np.random.randint(0, 2 * pad + 1, 2)
        x = x[..., oy:oy + H, ox:ox + W].reshape(B, C, 3, H, W)        # one shift per batch (cheap); varies across batches
        x = x * (1 + 0.2 * (torch.rand(B, C, 1, 1, 1, device=device) - 0.5))   # brightness jitter
    mean = torch.tensor(IMNET_MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMNET_STD, device=device).view(1, 1, 3, 1, 1)
    return (x - mean) / std


class ACTPolicy:
    """Closed-loop wrapper: policy.reset(); a = policy.act(obs) each control step. Temporal ensembling over overlapping chunks."""

    def __init__(self, ckpt=os.path.join(OUT, "act.pt"), device="cuda", ens_m=0.01, query_every=1):
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        self.cfg, self.stats, self.device = ck["cfg"], {k: np.asarray(v, dtype=np.float32) for k, v in ck["stats"].items()}, device
        self.model = ACT(**self.cfg).to(device).eval()
        self.model.load_state_dict(ck["model"])
        self.K, self.m, self.query_every = self.cfg["chunk"], ens_m, query_every
        self.reset()

    def reset(self):
        self.t, self.preds = 0, []       # preds: list of (t0, chunk (K, adim))

    @torch.no_grad()
    def predict_chunk(self, obs):
        imgs = torch.from_numpy(np.stack([np.ascontiguousarray(obs[k]) for k in OBS_KEYS]))[None]
        p = np.concatenate([obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]]).astype(np.float32)
        p = torch.from_numpy((p - self.stats["p_mean"]) / self.stats["p_std"])[None].to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            a, _, _ = self.model(prep_images(imgs, self.device), p)
        return a[0].float().cpu().numpy() * self.stats["a_std"] + self.stats["a_mean"]

    def act(self, obs):
        if self.t % self.query_every == 0:
            self.preds.append((self.t, self.predict_chunk(obs)))
        self.preds = [(t0, c) for t0, c in self.preds if self.t - t0 < self.K]
        cand = np.stack([c[self.t - t0] for t0, c in self.preds])           # oldest first
        w = np.exp(-self.m * np.arange(len(cand)))                          # ACT: oldest prediction gets the largest weight
        a = (cand * w[:, None]).sum(0) / w.sum()
        self.t += 1
        return np.clip(a, -1, 1)


def load_demos(paths, val_demos=10):
    """Load one or more demo files. Returns arrays, episode starts / lengths, and a per-episode validation flag (the last
    val_demos / n_files demos of each file)."""
    import h5py
    paths = [paths] if isinstance(paths, str) else list(paths)
    L, Hd, P, A, starts, lens, val = [], [], [], [], [], [], []
    n = 0
    for path in paths:
        with h5py.File(path, "r") as f:
            nd = int(f["data"].attrs["n_demos"])
            for i in range(nd):
                g = f[f"data/demo_{i}"]
                L.append(g["left"][:]); Hd.append(g["hand"][:]); P.append(g["proprio"][:]); A.append(g["actions"][:])
                starts.append(n); lens.append(len(A[-1])); n += lens[-1]
                val.append(i >= nd - val_demos // len(paths))
    return np.concatenate(L), np.concatenate(Hd), np.concatenate(P), np.concatenate(A), np.array(starts), np.array(lens), np.array(val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", nargs="+", default=[os.path.join(OUT, "demos.hdf5")], help="one or more demo files (mixed training)")
    ap.add_argument("--out", default=os.path.join(OUT, "act.pt"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_backbone", type=float, default=3e-5)
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--kl", type=float, default=0.0, help="KL weight; > 0 turns the CVAE on")
    ap.add_argument("--val_demos", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    t0 = time.time()
    L, Hd, P, A, starts, lens, val_ep = load_demos(a.demos, a.val_demos)
    N, K = len(A), a.chunk
    print(f"{len(starts)} demos, {N} steps, loaded in {time.time() - t0:.0f} s", flush=True)
    # chunk targets: pad past the episode end with a 'stay' action (zero motion, last gripper command), so the policy learns to hold after finishing
    ep = np.repeat(np.arange(len(starts)), lens)
    end = (starts + lens)[ep]
    idx = np.arange(N)[:, None] + np.arange(K)[None]
    over = idx >= end[:, None]
    idx = np.minimum(idx, end[:, None] - 1)
    stats = dict(a_mean=A.mean(0), a_std=np.maximum(A.std(0), 0.02), p_mean=P.mean(0), p_std=np.maximum(P.std(0), 1e-3))
    An = (A - stats["a_mean"]) / stats["a_std"]
    stay = np.zeros(7, dtype=np.float32)
    val_mask = val_ep[ep]
    tr_idx, va_idx = np.where(~val_mask)[0], np.where(val_mask)[0]
    Lt, Ht = torch.from_numpy(L), torch.from_numpy(Hd)
    Pn = torch.from_numpy(((P - stats["p_mean"]) / stats["p_std"]).astype(np.float32))

    def batch(ix, train):
        imgs = torch.stack([Lt[ix], Ht[ix]], 1)
        tgt = An[idx[ix]].copy()                                            # (B, K, 7)
        ov = over[ix]
        if ov.any():
            last = A[idx[ix]][:, -1:, :]                                    # last real action of the episode
            pad = np.broadcast_to(stay, tgt.shape).copy()
            pad[..., 6] = np.broadcast_to(last[..., 6], pad[..., 6].shape)
            pad = (pad - stats["a_mean"]) / stats["a_std"]
            tgt[ov] = pad[ov]
        return prep_images(imgs, dev, train=train), Pn[ix].to(dev), torch.from_numpy(tgt.astype(np.float32)).to(dev)

    cfg = dict(chunk=K, cvae=a.kl > 0)
    model = ACT(**cfg).to(dev)
    bb = [p for n, p in model.named_parameters() if n.startswith("backbones")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbones")]
    opt = torch.optim.AdamW([dict(params=rest, lr=a.lr), dict(params=bb, lr=a.lr_backbone)], weight_decay=1e-4)
    base = [a.lr, a.lr_backbone]
    log = open(os.path.join(OUT, "act_train.log"), "a")

    def say(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    say(f"== train {vars(a)} params {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

    @torch.no_grad()
    def validate():
        model.eval()
        tot, n = 0.0, 0
        for i in range(0, len(va_idx), 256):
            ix = va_idx[i:i + 256]
            im, p, t = batch(ix, False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr, _, _ = model(im, p)
            tot += F.l1_loss(pr.float(), t, reduction="sum").item() / (K * 7); n += len(ix)
        model.train()
        return tot / max(n, 1)

    model.train()
    ema, t1 = None, time.time()
    for step in range(1, a.steps + 1):
        f = min(1.0, step / 500) * 0.5 * (1 + math.cos(math.pi * step / a.steps)) * 0.95 + 0.05 * min(1.0, step / 500)
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f
        ix = np.sort(np.random.choice(tr_idx, a.bs, replace=False))
        im, p, t = batch(ix, True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pr, mu, logvar = model(im, p, t if a.kl > 0 else None)
        l1 = F.l1_loss(pr.float(), t)
        loss = l1
        if mu is not None:
            kl = (-0.5 * (1 + logvar.float() - mu.float().pow(2) - logvar.float().exp())).sum(-1).mean()
            loss = l1 + a.kl * kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema = l1.item() if ema is None else 0.98 * ema + 0.02 * l1.item()
        if step % 500 == 0 or step == a.steps:
            say(f"step {step} train_l1 {ema:.4f} val_l1 {validate():.4f} lr {base[0] * f:.2e} {time.time() - t1:.0f} s")
        if step % 5000 == 0 or step == a.steps:
            torch.save(dict(model=model.state_dict(), cfg=cfg, stats={k: v.tolist() for k, v in stats.items()}, step=step, args=vars(a),
                            train_l1=ema, wall_s=time.time() - t1), a.out)
    say(f"done: {a.steps} steps, final train_l1 (ema, normalised actions) {ema:.4f}, val_l1 {validate():.4f}, wall {time.time() - t1:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()

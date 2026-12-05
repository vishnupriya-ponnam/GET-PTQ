"""Train SDSeg on GET's train split, without SDSeg's pytorch-lightning stack.

SDSeg's official trainer (main.py) needs pytorch-lightning 1.4 on Python 3.8, which doesn't install
on current Colab. This script reproduces SDSeg's training step with plain PyTorch, using SDSeg's own
network code (ldm modules) and settings from its yaml config:

* init: UNet from the LDM lsun_churches256 checkpoint (UNet only, first conv zero-padded from 4 to 8
  input channels, as SDSeg.init_from_ckpt does); condition encoder from the kl-f8 VAE encoder;
  frozen kl-f8 VAE as the first stage. scale_by_std: scale_factor = 1 / std of the first batch's
  mask latents.
* data: GET train split, image bicubic / mask nearest resize to 256, random h/v flips (SDSeg's KSEG
  train transform); mask -> 3-channel {-1, 1} -> VAE latent (posterior sample) * scale_factor.
* loss: L1(eps_pred, noise) + L1(x0_pred, z0)  (SDSeg.p_losses with loss_type l1, logvar 0, elbo weight 0)
* optimizer: AdamW over UNet + condition encoder, lr = base_lr * batch (SDSeg/LDM scale_lr),
  linear warm-up over 10k steps; EMA 0.9999 of the UNet (LitEma schedule).
* model selection: the team's rule for models trained here (as for GSS, scripts/train_gss.py):
  n_val = max(4, round(10% of GET's train split)), seed 0, held out and never trained on; every
  --eval_every steps the EMA model is scored with SDSeg's one-step inference exactly like the test
  metric (probability resized to 224, >= 0.5, mean per-image hard Dice, both-empty = 0) and the best
  is kept ("train_val_split_hard_dice"). The test split is never used.

Speed-up: the frozen VAE latent moments of every train mask are cached once for all 4 flip variants,
so the VAE encoder doesn't run in the training loop. Sampling from the cached posterior is identical
to encoding the flipped mask each step.

Checkpoints use SDSeg's key layout (model.diffusion_model.*, cond_stage_model.*, first_stage_model.*,
scale_factor). To fit Google Drive (the UNet alone is 1.2 GB in FP32):
* best.ckpt (~1.7 GB): inference only; the EMA UNet weights are stored as model.diffusion_model.*
  and the file is marked unet_weights = "ema" (get_ptq/adapters/sdseg.py reads that).
* last.ckpt (~5.1 GB): resume state (raw + EMA UNet, condition encoder, optimizer, RNG); the frozen
  VAE is not stored, it is reloaded from --vae_ckpt. Deleted when training finishes (unless
  --keep_last); done.json then records that training completed, so a re-run does nothing.

Example:
  python scripts/train_sdseg.py --code_root ../Stable-Diffusion-Seg --config configs/sdseg_get.yaml \
      --unet_init ../Stable-Diffusion-Seg/models/ldm/lsun_churches256/model.ckpt \
      --vae_ckpt ../Stable-Diffusion-Seg/models/first_stage_models/kl-f8/model.ckpt \
      --data_dir ../GET/Dataset/busi --split_file ../GET/Dataset/busi/busi_train_test_names.pkl \
      --out checkpoints/sdseg/busi --max_steps 30000
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from get_ptq.adapters.base import torch_load  # noqa: E402
from get_ptq.adapters.sdseg import build_sdseg, linear_alphas_cumprod  # noqa: E402
from get_ptq.data import load_pair  # noqa: E402
from get_ptq.metrics import dice_iou  # noqa: E402
from get_ptq.multistage import load_split, to_eval_mask, train_val_split  # noqa: E402


# ---------------------------------------------------------------------------- data
def load_train_pair(data_dir, name, size=256):
    img = Image.open(os.path.join(data_dir, "images", name + ".png")).convert("RGB")
    msk = Image.open(os.path.join(data_dir, "masks", name + ".png")).convert("RGB")
    img = np.asarray(img.resize((size, size), Image.BICUBIC), np.float32) / 255.0 * 2 - 1
    msk = (np.asarray(msk.resize((size, size), Image.NEAREST)) > 128).astype(np.float32) * 2 - 1
    return img.transpose(2, 0, 1), msk.transpose(2, 0, 1)


def flip(x, k):
    """k in 0..3: bit 0 = horizontal flip, bit 1 = vertical flip (works on (..., H, W))."""
    if k & 1:
        x = x.flip(-1)
    if k & 2:
        x = x.flip(-2)
    return x


# ---------------------------------------------------------------------------- init
def init_unet_from_ldm(unet, path):
    """SDSeg.init_from_ckpt(only_model=True): load UNet weights, zero-pad mismatched conv inputs."""
    sd = torch_load(path)
    sd = sd.get("state_dict", sd)
    pre = {k[len("model.diffusion_model."):]: v for k, v in sd.items() if k.startswith("model.diffusion_model.")}
    own = unet.state_dict()
    for k, v in own.items():
        if k not in pre:
            continue
        p = pre[k]
        if p.shape == v.shape:
            own[k] = p
        elif p.dim() == 4 and p.shape[1] < v.shape[1]:
            own[k] = torch.cat([p, torch.zeros(p.shape[0], v.shape[1] - p.shape[1], *p.shape[2:])], dim=1)
            print(f"zero-padded {k}: {tuple(p.shape)} -> {tuple(v.shape)}")
        else:
            raise ValueError(f"shape mismatch for {k}: {tuple(p.shape)} vs {tuple(v.shape)}")
    unet.load_state_dict(own)


def init_vae(cond, first, path, cond_too=True):
    sd = torch_load(path)
    sd = sd.get("state_dict", sd)
    first.load_state_dict({k: v for k, v in sd.items() if not k.startswith("loss.")}, strict=True)
    if not cond_too:
        return
    enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    cond.encoder.load_state_dict(enc, strict=True)


class EMA:
    """ldm.modules.ema.LitEma: decay = min(0.9999, (1 + n) / (10 + n))."""

    def __init__(self, model, decay=0.9999):
        self.decay, self.n = decay, 0
        self.shadow = {k: p.detach().clone() for k, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for k, p in model.named_parameters():
            self.shadow[k].sub_((1 - d) * (self.shadow[k] - p.detach()))

    def state_for_checkpoint(self):
        return {"model_ema." + ("diffusion_model." + k).replace(".", ""): v.cpu() for k, v in self.shadow.items()}


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code_root", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--unet_init", required=True, help="LDM lsun_churches256 model.ckpt")
    ap.add_argument("--vae_ckpt", required=True, help="kl-f8 model.ckpt")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--base_lr", type=float, default=None, help="default: the config's base_learning_rate")
    ap.add_argument("--warmup", type=int, default=10000)
    ap.add_argument("--max_steps", type=int, default=30000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--val_fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                    help="FP16 autocast for training speed on a T4 (evaluation is always FP32)")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.ckpt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--keep_last", action="store_true", help="keep last.ckpt (5 GB) after training")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = a.device
    if dev == "cpu":
        a.amp = False
    os.makedirs(a.out, exist_ok=True)
    done = os.path.join(a.out, "done.json")
    if os.path.isfile(done):
        info = json.load(open(done))
        if info["max_steps"] >= a.max_steps:
            print(f"already trained ({info}); use {os.path.join(a.out, 'best.ckpt')}")
            return
        if a.resume and os.path.isfile(os.path.join(a.out, "last.ckpt")):  # kept with --keep_last
            os.remove(done)
        else:
            raise SystemExit(f"{a.out} finished at {info['max_steps']} steps and its resume state was deleted; "
                             "use a new --out folder to train longer")

    unet, cond, first, p = build_sdseg(a.code_root, a.config)
    acp = linear_alphas_cumprod(p).float().to(dev)
    T = len(acp)
    base_lr = a.base_lr if a.base_lr is not None else float(yaml_lr(a.config))
    lr = base_lr * a.batch_size  # LDM scale_lr (1 GPU, no grad accumulation)

    # ------------------------------------------------ data split (train / held-out val, both from GET train)
    names = load_split(a.split_file, "train")
    tr_names, val_names = train_val_split(names, a.val_fraction, a.seed)
    print(f"train {len(tr_names)} / held-out val {len(val_names)} (from GET train split)")
    tr = [load_train_pair(a.data_dir, n) for n in tr_names]
    va = [(load_train_pair(a.data_dir, n)[0], load_pair(a.data_dir, n)[1]) for n in val_names]  # GT as in eval
    tr_img = torch.from_numpy(np.stack([x for x, _ in tr]))
    tr_msk = torch.from_numpy(np.stack([m for _, m in tr]))

    step0, best = 0, -1.0
    ema = None
    if a.resume and os.path.isfile(os.path.join(a.out, "last.ckpt")):
        ck = torch_load(os.path.join(a.out, "last.ckpt"))
        sd = ck["state_dict"]
        unet.load_state_dict({k[len("model.diffusion_model."):]: v for k, v in sd.items() if k.startswith("model.diffusion_model.")})
        cond.load_state_dict({k[len("cond_stage_model."):]: v for k, v in sd.items() if k.startswith("cond_stage_model.")})
        init_vae(torch.nn.Module(), first, a.vae_ckpt, cond_too=False)  # frozen, not stored in last.ckpt
        scale_factor = float(sd["scale_factor"])
        step0, best = ck["global_step"], ck.get("best_val_dice", -1.0)
        print(f"resumed at step {step0}, best val Dice {best:.4f}")
    else:
        init_unet_from_ldm(unet, a.unet_init)
        init_vae(cond, first, a.vae_ckpt)
        scale_factor = None

    unet.to(dev).train()
    cond.to(dev).train()
    first.to(dev).eval().requires_grad_(False)

    # ------------------------------------------------ cache mask latent moments for the 4 flip variants
    with torch.no_grad():
        moments = []
        for k in range(4):
            mk = []
            for i in range(0, len(tr_msk), 8):
                x = flip(tr_msk[i:i + 8], k).to(dev)
                mk.append(first.quant_conv(first.encoder(x)).cpu())
            moments.append(torch.cat(mk))
        moments = torch.stack(moments, 1)  # (N, 4 flips, 8, 32, 32)
        if scale_factor is None:  # scale_by_std on the first batch
            m0 = moments[:a.batch_size, 0].to(dev)
            mean, logvar = torch.chunk(m0, 2, dim=1)
            z = mean + torch.exp(0.5 * logvar.clamp(-30, 20)) * torch.randn_like(mean)
            scale_factor = float(1.0 / z.flatten().std())
            print(f"scale_factor = {scale_factor:.5f}")

    params = list(unet.parameters()) + list(cond.parameters())
    opt = torch.optim.AdamW(params, lr=lr)
    ema = EMA(unet)
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp)
    if a.resume and step0:
        opt.load_state_dict(ck["optimizer"])
        for k in ema.shadow:
            ema.shadow[k].copy_(ck["state_dict"]["model_ema." + ("diffusion_model." + k).replace(".", "")].to(dev))
        ema.n = ck.get("ema_n", step0)
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        if "rng" in ck:
            torch.set_rng_state(ck["rng"]["torch"])
            np.random.set_state(ck["rng"]["numpy"])
        del ck

    sqrt_a, sqrt_1ma = acp.sqrt(), (1 - acp).sqrt()

    def warm(step):  # LambdaLinearScheduler(warm_up_steps=[warmup], f_start=1e-6, f_max=1, f_min=1)
        return 1e-6 + (1 - 1e-6) * step / a.warmup if step < a.warmup else 1.0

    meta = {"config": os.path.abspath(a.config), "data_dir": a.data_dir, "split_file": a.split_file,
            "val_names": val_names, "n_fit": len(tr_names), "args": vars(a),
            "selection": "train_val_split_hard_dice"}

    def save(path, step, val_dice, resume_state):
        unet_sd = {k: v.detach().cpu() for k, v in unet.state_dict().items()}
        if resume_state:
            sd = {"model.diffusion_model." + k: v for k, v in unet_sd.items()}
            sd.update(ema.state_for_checkpoint())
        else:  # inference checkpoint: EMA weights as the UNet weights
            unet_sd.update({k: v.cpu() for k, v in ema.shadow.items()})
            sd = {"model.diffusion_model." + k: v for k, v in unet_sd.items()}
            sd.update({"first_stage_model." + k: v.detach().cpu() for k, v in first.state_dict().items()})
        sd.update({"cond_stage_model." + k: v.detach().cpu() for k, v in cond.state_dict().items()})
        sd["scale_factor"] = torch.tensor(scale_factor)
        ck = {"state_dict": sd, "global_step": step, "best_val_dice": val_dice, "train_meta": meta}
        if resume_state:
            ck.update(optimizer=opt.state_dict(), scaler=scaler.state_dict(), ema_n=ema.n,
                      rng={"torch": torch.get_rng_state(), "numpy": np.random.get_state()})
        else:
            ck["unet_weights"] = "ema"
        torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)

    @torch.no_grad()
    def val_dice():
        """SDSeg one-step inference with EMA weights on the held-out images (fixed noise)."""
        backup = {k: p.detach().clone() for k, p in unet.named_parameters()}
        for k, p in unet.named_parameters():
            p.copy_(ema.shadow[k])
        unet.eval()
        cond.eval()
        a_T = acp[T - 1]
        g = torch.Generator(device=dev).manual_seed(1234)
        ds = []
        for img, gt in va:
            x = torch.from_numpy(img)[None].to(dev)
            c = cond(x)
            noise = torch.randn(c.shape, generator=g, device=dev)
            eps = unet(torch.cat([noise, c], 1), torch.full((1,), T - 1, device=dev, dtype=torch.long))
            z0 = (noise - (1 - a_T).sqrt() * eps) / a_T.sqrt()
            out = first.decoder(first.post_quant_conv(z0 / scale_factor))
            prob = ((out + 1) / 2).clamp(0, 1).mean(1, keepdim=True)
            ds.append(dice_iou(to_eval_mask(prob), gt)[0])  # same scoring as the test metrics
        for k, p in unet.named_parameters():
            p.copy_(backup[k])
        unet.train()
        cond.train()
        return float(np.mean(ds))

    # ------------------------------------------------ training loop
    n = len(tr_img)
    t0 = time.time()
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    for step in range(step0, a.max_steps):
        for gq in opt.param_groups:
            gq["lr"] = lr * warm(step)
        idx = torch.from_numpy(np.random.randint(0, n, a.batch_size))
        fl = np.random.randint(0, 4, a.batch_size)
        img = torch.stack([flip(tr_img[i], int(k)) for i, k in zip(idx.tolist(), fl)]).to(dev)
        mom = torch.stack([moments[i, int(k)] for i, k in zip(idx.tolist(), fl)]).to(dev)
        mean, logvar = torch.chunk(mom, 2, dim=1)
        z0 = scale_factor * (mean + torch.exp(0.5 * logvar.clamp(-30, 20)) * torch.randn_like(mean))
        t = torch.randint(0, T, (a.batch_size,), device=dev)
        noise = torch.randn_like(z0)
        sa, s1 = sqrt_a[t].view(-1, 1, 1, 1), sqrt_1ma[t].view(-1, 1, 1, 1)
        x_t = sa * z0 + s1 * noise
        with torch.autocast("cuda" if dev != "cpu" else "cpu", dtype=torch.float16, enabled=a.amp):
            c = cond(img)
            eps = unet(torch.cat([x_t, c], 1), t)
        eps = eps.float()
        x0_pred = (x_t - s1 * eps) / sa
        loss_simple = F.l1_loss(eps, noise)
        loss_seg = F.l1_loss(x0_pred, z0)
        loss = loss_simple + loss_seg
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        ema.update(unet)

        s = step + 1
        if s % 100 == 0:
            rec = {"step": s, "loss": loss.item(), "loss_simple": loss_simple.item(), "loss_seg": loss_seg.item(),
                   "lr": opt.param_groups[0]["lr"], "it_per_s": 100 / (time.time() - t0)}
            print(json.dumps(rec))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t0 = time.time()
        if s % a.eval_every == 0 or s == a.max_steps:
            d = val_dice()
            improved = d > best
            best = max(best, d)
            print(f"step {s}: held-out val Dice (EMA, one step) {d:.4f}{'  <- best' if improved else ''}")
            log.write(json.dumps({"step": s, "val_dice": d}) + "\n")
            log.flush()
            if improved:
                save(os.path.join(a.out, "best.ckpt"), s, d, resume_state=False)
            if s < a.max_steps or a.keep_last:
                save(os.path.join(a.out, "last.ckpt"), s, best, resume_state=True)
            t0 = time.time()
    log.close()
    best_ck = torch_load(os.path.join(a.out, "best.ckpt"))
    with open(done, "w") as f:
        json.dump({"max_steps": a.max_steps, "best_step": best_ck["global_step"], "best_val_dice": best,
                   "n_fit": len(tr_names), "n_val": len(val_names), "selection": "train_val_split_hard_dice"}, f)
    if not a.keep_last and os.path.isfile(os.path.join(a.out, "last.ckpt")):
        os.remove(os.path.join(a.out, "last.ckpt"))
    print(f"done; best held-out val Dice {best:.4f} at step {best_ck['global_step']}; "
          f"use {os.path.join(a.out, 'best.ckpt')}")


def yaml_lr(config_path):
    import yaml
    with open(config_path) as f:
        return yaml.safe_load(f)["model"]["base_learning_rate"]


if __name__ == "__main__":
    main()

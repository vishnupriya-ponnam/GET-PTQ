"""Gate 6 medical GSS-FF training CLI (`ADAPTER_IMPLEMENTATION_HANDOFF.md` §7, `GSS_IMPLEMENTATION_ADVERSARIAL_REVIEW` F02/F07/F08).

Supports:
1. Tiny-set overfit & memory/throughput pilot (`--overfit_n 4 --epochs 50`) on T4 — automatically writes
   to `<out_dir>_overfit_n<N>` so pilot weights NEVER overwrite a real baseline checkpoint!
2. Full training on `bus`, `busi`, `glas`, or `kvasir-instrument` using the exact GET `.pkl` train split.
3. Unbiased checkpoint selection (`--val_fraction 0.1`, default): holds out a deterministic slice of
   the training split (`seed=0`) so the test split is NEVER touched during training or model selection!
4. Exact sample-weighted gradient accumulation (handles remainder batches cleanly without underweighting
   the final step) + finite gradient checks before every `optimizer.step()`.
5. Periodic recoverable state (`resume_latest.pt` + `--resume`) so 6h Slurm walltime limits never lose
   progress, and full provenance (`config_sha256`, `dalle_decoder_sha256`, `split_sha256`) embedded inside
   every exported inference checkpoint.

Augmentations (pinned, plain NumPy/Torch — no external `albumentations` version drift):
  - Random horizontal flip (`p=0.5`), random vertical flip (`p=0.5`), random 90-degree rotation (`p=0.5`
    to rotate; when triggered, `k` chosen uniformly from `{1, 2, 3}`).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from get_ptq.data import check_dataset, load_pair, split_names  # noqa: E402
from get_ptq.metrics import dice_iou  # noqa: E402
from get_ptq.models.base import file_identity, sha256_file  # noqa: E402
from get_ptq.models.gss_arch import (  # noqa: E402
    GSSDecoderStage,
    build_backbone_from_cfg,
    build_head_from_cfg,
    load_dalle_model,
    load_gss_config,
)
from get_ptq.models.gss_arch.gss_train import (  # noqa: E402
    GSSSegmentorTrainModule,
    build_gss_param_groups,
    check_gradients_finite,
)


class MedicalGSSDataset(Dataset):
    """Loads canonical `(3, 224, 224) float32 in [-1, 1]` and `{0, 1}` semantic GT masks."""

    def __init__(self, data_dir: str, names: list[str], augment: bool = False, seed: int = 0):
        self.items = [load_pair(data_dir, n) for n in names]
        self.names = list(names)
        self.augment = bool(augment)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        img, gt = self.items[idx]
        img = img.copy()
        gt = gt.copy()
        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, :, ::-1].copy()
                gt = gt[:, ::-1].copy()
            if np.random.rand() < 0.5:
                img = img[:, ::-1, :].copy()
                gt = gt[::-1, :].copy()
            if np.random.rand() < 0.5:
                k = int(np.random.randint(1, 4))  # exact p=0.5 rotation across {90, 180, 270} deg
                img = np.rot90(img, k=k, axes=(1, 2)).copy()
                gt = np.rot90(gt, k=k, axes=(0, 1)).copy()
        return torch.from_numpy(img), torch.from_numpy(gt).long()


@torch.no_grad()
def evaluate_hard_dice(model: GSSSegmentorTrainModule, ds: MedicalGSSDataset, device: str) -> dict:
    was_training = model.training
    model.eval()
    dices, ious = [], []
    for i in range(len(ds)):
        img, gt = ds.items[i]
        x = torch.from_numpy(img[None]).to(device)
        pred = model.predict_mask(x).squeeze().cpu().numpy().astype(np.uint8)
        d, u = dice_iou(pred, gt)
        dices.append(d)
        ious.append(u)
    if was_training:
        model.train()
    return {
        "dice_mean": float(np.mean(dices)) if dices else 0.0,
        "iou_mean": float(np.mean(ious)) if ious else 0.0,
        "n": len(dices),
    }


def poly_lr(base_lr: float, step: int, total_steps: int, warmup_steps: int,
            warmup_ratio: float = 1e-6, power: float = 1.0, min_lr: float = 0.0) -> float:
    """Matches upstream MMCV `PolyLrUpdaterHook` (`warmup='linear'`, `power=1.0`, `min_lr=0.0`)."""
    decay_factor = min_lr + (base_lr - min_lr) * ((1.0 - (step / float(max(1, total_steps)))) ** power)
    if warmup_steps > 0 and step < warmup_steps:
        alpha = step / float(max(1, warmup_steps))
        return decay_factor * (warmup_ratio + (1.0 - warmup_ratio) * alpha)
    return decay_factor


def _atomic_torch_save(obj: dict, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["bus", "busi", "glas", "kvasir-instrument"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--dalle_dir", required=True, help="dir with encoder.pkl and decoder.pkl")
    ap.add_argument("--pretrained_backbone", required=True, help="path to resnet50_v1c-2cccc1ad.pth")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--config", default=None, help="override gss_ff_r50_medical.yaml")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch_size", type=int, default=4, help="physical microbatch size per forward/backward")
    ap.add_argument("--grad_accum", type=int, default=2, help="gradient accumulation steps (4*2 = effective batch 8)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--warmup_epochs", type=int, default=10)
    ap.add_argument("--val_fraction", type=float, default=0.1,
                    help="fraction of train split held out for checkpoint selection (0 = use train loss / last)")
    ap.add_argument("--eval_every", type=int, default=10, help="evaluate val hard-mask Dice every N epochs")
    ap.add_argument("--save_resume_every", type=int, default=20,
                    help="save recoverable resume_latest.pt every N epochs for Slurm preemption/timeout safety")
    ap.add_argument("--resume", action="store_true", help="resume from <out_dir>/resume_latest.pt if present")
    ap.add_argument("--overfit_n", type=int, default=0,
                    help="if >0, run Gate 6 tiny-set overfit pilot on first N training images (writes to <out_dir>_overfit_n<N>)")
    ap.add_argument("--token_loss_weight", type=float, default=None,
                    help="override YAML head.loss_weights.token_ce (default from YAML: 0.8)")
    ap.add_argument("--pixel_loss_weight", type=float, default=None,
                    help="override YAML head.loss_weights.pixel_ce (default from YAML: 0.2)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out_dir = a.out_dir
    if a.overfit_n > 0 and not out_dir.endswith(f"_overfit_n{a.overfit_n}"):
        out_dir = f"{out_dir.rstrip('/')}_overfit_n{a.overfit_n}"
    os.makedirs(out_dir, exist_ok=True)

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    default_cfg = Path(__file__).resolve().parent.parent / "get_ptq" / "models" / "configs" / "gss_ff_r50_medical.yaml"
    cfg_path = str(Path(a.config).resolve()) if a.config else str(default_cfg)
    cfg = load_gss_config(cfg_path)
    cfg_sha = sha256_file(cfg_path)

    lw_cfg = cfg["head"].get("loss_weights", {})
    tok_w = float(a.token_loss_weight) if a.token_loss_weight is not None else float(lw_cfg.get("token_ce", 0.8))
    pix_w = float(a.pixel_loss_weight) if a.pixel_loss_weight is not None else float(lw_cfg.get("pixel_ce", 0.2))

    check_dataset(None, a.dataset, a.data_dir, a.split_file)
    split_sha = sha256_file(a.split_file)

    all_train_names = split_names(None, a.dataset, "train", a.split_file)
    if a.overfit_n > 0:
        fit_names = all_train_names[:a.overfit_n]
        val_names = fit_names
        augment = False
    elif a.val_fraction > 0.0:
        rng = np.random.RandomState(a.seed)
        perm = rng.permutation(len(all_train_names))
        n_val = max(4, int(round(len(all_train_names) * a.val_fraction)))
        val_idx = sorted(perm[:n_val].tolist())
        fit_idx = sorted(perm[n_val:].tolist())
        fit_names = [all_train_names[i] for i in fit_idx]
        val_names = [all_train_names[i] for i in val_idx]
        augment = True
    else:
        fit_names = all_train_names
        val_names = []
        augment = True

    fit_ds = MedicalGSSDataset(a.data_dir, fit_names, augment=augment, seed=a.seed)
    val_ds = MedicalGSSDataset(a.data_dir, val_names, augment=False, seed=a.seed) if val_names else None
    drop_last = len(fit_ds) > a.batch_size and a.overfit_n == 0
    loader = DataLoader(fit_ds, batch_size=min(a.batch_size, len(fit_ds)), shuffle=True,
                        drop_last=drop_last, num_workers=0, pin_memory=(device == "cuda"))

    backbone = build_backbone_from_cfg(cfg)
    bb_info = backbone.backbone.load_pretrained(a.pretrained_backbone, strict_backbone=True)
    head = build_head_from_cfg(cfg, include_pixel_branch=True)

    enc_pkl = os.path.join(a.dalle_dir, "encoder.pkl")
    dec_pkl = os.path.join(a.dalle_dir, "decoder.pkl")
    dec_sha = sha256_file(dec_pkl)
    dalle_enc = load_dalle_model(enc_pkl, device=device, force_fp32=True)
    dalle_dec = load_dalle_model(dec_pkl, device=device, force_fp32=True)
    in_h, in_w = tuple(cfg["input"]["size"])
    align_corners = bool(cfg["head"].get("interpolate", {}).get("align_corners", False))
    dec_stage = GSSDecoderStage(
        dalle_dec, semantic_palette=cfg["palette"]["semantic"], out_size=(in_h, in_w), align_corners=align_corners
    )

    model = GSSSegmentorTrainModule(
        backbone, head, dalle_enc, dec_stage,
        token_loss_weight=tok_w,
        pixel_loss_weight=pix_w,
    ).to(device)

    n_bb_params = sum(p.numel() for p in backbone.parameters())
    n_hd_inf_params = sum(
        p.numel() for n, p in head.named_parameters()
        if not n.startswith(("convs_pixel.", "fusion_conv_pixel.", "conv_seg_pixel."))
    )
    n_hd_all_params = sum(p.numel() for p in head.parameters())
    print(f"GSS-FF R50 medical adaptation on {a.dataset}: "
          f"backbone={n_bb_params/1e6:.2f}M, head_infer={n_hd_inf_params/1e6:.2f}M "
          f"(backbone+head_infer={(n_bb_params+n_hd_inf_params)/1e6:.2f}M, with_aux={(n_bb_params+n_hd_all_params)/1e6:.2f}M)")
    print(f"Split: fit={len(fit_names)} val={len(val_names)} (test set untouched!) | "
          f"microbatch={a.batch_size} grad_accum={a.grad_accum} loss_weights=({tok_w},{pix_w}) epochs={a.epochs}")

    param_groups = build_gss_param_groups(model, base_lr=a.lr, weight_decay=a.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=a.lr, betas=(0.9, 0.999))

    updates_per_epoch = max(1, (len(loader) + a.grad_accum - 1) // a.grad_accum)
    total_updates = max(1, a.epochs * updates_per_epoch)
    warmup_updates = a.warmup_epochs * updates_per_epoch

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    curve_path = os.path.join(out_dir, "learning_curve.csv")
    best_ckpt = os.path.join(out_dir, f"gss_{a.dataset}_best.pth")
    last_ckpt = os.path.join(out_dir, f"gss_{a.dataset}_last.pth")
    resume_path = os.path.join(out_dir, "resume_latest.pt")
    manifest_path = os.path.join(out_dir, "train_manifest.json")

    start_epoch = 1
    best_val_dice = -1.0
    best_epoch = -1
    global_update = 0

    # Immutable identity of this training run: an exact resume must match it field-for-field.
    train_identity = {
        "dataset": a.dataset, "config_sha256": cfg_sha, "dalle_decoder_sha256": dec_sha,
        "split_sha256": split_sha, "token_loss_weight": tok_w, "pixel_loss_weight": pix_w,
        "microbatch": a.batch_size, "grad_accum": a.grad_accum, "seed": a.seed,
        "lr": a.lr, "weight_decay": a.weight_decay, "warmup_epochs": a.warmup_epochs,
        "epochs": a.epochs, "val_fraction": a.val_fraction, "overfit_n": a.overfit_n,
        "fit_ids_sha256": hashlib.sha256("\n".join(fit_names).encode()).hexdigest(),
        "val_ids_sha256": hashlib.sha256("\n".join(val_names).encode()).hexdigest(),
        "pretrained_backbone_sha256": sha256_file(a.pretrained_backbone),
    }
    train_identity_sha = hashlib.sha256(json.dumps(train_identity, sort_keys=True).encode()).hexdigest()
    run_artifacts = [curve_path, best_ckpt, last_ckpt, resume_path, manifest_path]
    parent_run = None

    if a.resume:
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"--resume given but {resume_path} does not exist")
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        saved_id = st.get("identity")
        if not isinstance(saved_id, dict):
            raise ValueError(f"{resume_path} has no training identity (legacy resume file); refusing to continue")
        diffs = [f"{k}: saved={saved_id.get(k)!r} now={train_identity.get(k)!r}"
                 for k in sorted(set(saved_id) | set(train_identity)) if saved_id.get(k) != train_identity.get(k)]
        if diffs:
            raise ValueError("--resume identity mismatch (exact resume requires identical settings; start a new "
                             "--out_dir for a fine-tune or schedule change):\n  " + "\n  ".join(diffs))
        model.backbone.backbone.load_state_dict(st["backbone"])
        model.decode_head.load_state_dict(st["decode_head"])
        optimizer.load_state_dict(st["optimizer"])
        for state in optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(device)
        start_epoch = int(st["epoch"]) + 1
        best_val_dice = float(st["best_val_dice"])
        best_epoch = int(st["best_epoch"])
        global_update = int(st["global_update"])
        parent_run = {"resumed_from_epoch": int(st["epoch"]), "identity_sha256": train_identity_sha}
        rng = st.get("rng")
        if rng:
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"].cpu())
            if torch.cuda.is_available() and rng.get("cuda") is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
        # Drop learning-curve rows written after the saved checkpoint (interrupted epochs) to avoid duplicates
        if os.path.isfile(curve_path):
            with open(curve_path, newline="") as f:
                kept = [r for r in csv.DictReader(f) if int(r["epoch"]) < start_epoch]
            with open(curve_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[
                    "epoch", "lr", "loss", "loss_token", "loss_pixel", "token_acc",
                    "val_dice", "val_iou", "peak_vram_mb", "elapsed_s"])
                w.writeheader()
                w.writerows(kept)
        print(f"Resumed from {resume_path} at epoch {start_epoch} (best_val_dice={100*best_val_dice:.2f}% @ {best_epoch})")
    else:
        stale = [p for p in run_artifacts if os.path.exists(p)]
        if stale:
            raise FileExistsError(
                f"{out_dir} already contains artifacts from a previous run: {[os.path.basename(p) for p in stale]}. "
                "Use --resume to continue it exactly, or choose a fresh --out_dir.")

    provenance_meta = {
        "train_identity_sha256": train_identity_sha,
        "parent_run": parent_run,
        "adaptation": cfg.get("adaptation"),
        "dataset": a.dataset,
        "config_path": cfg_path,
        "config_sha256": cfg_sha,
        "dalle_decoder_sha256": dec_sha,
        "split_sha256": split_sha,
        "token_loss_weight": tok_w,
        "pixel_loss_weight": pix_w,
        "microbatch": a.batch_size,
        "grad_accum": a.grad_accum,
        "fit_ids": fit_names,
        "val_ids": val_names,
        "seed": a.seed,
    }

    # Write initial start-of-run manifest immediately so Slurm logs/provenance exist even if interrupted
    with open(manifest_path, "w") as f:
        json.dump({"status": "running", **provenance_meta, "args": vars(a)}, f, indent=2)

    t_start = time.time()
    n_batches = len(loader)
    csv_mode = "a" if (start_epoch > 1 and os.path.isfile(curve_path)) else "w"

    with open(curve_path, csv_mode, newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=[
            "epoch", "lr", "loss", "loss_token", "loss_pixel", "token_acc",
            "val_dice", "val_iou", "peak_vram_mb", "elapsed_s"
        ])
        if csv_mode == "w":
            writer.writeheader()

        for epoch in range(start_epoch, a.epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            ep_loss = ep_tok = ep_pix = ep_acc = 0.0
            n_steps = 0

            for step_idx, (imgs, gts) in enumerate(loader):
                # Exact window size for this accumulation group (fixes remainder underweighting!)
                group_start = (step_idx // a.grad_accum) * a.grad_accum
                group_size = min(a.grad_accum, n_batches - group_start)

                imgs = imgs.to(device, non_blocking=True)
                gts = gts.to(device, non_blocking=True)
                out = model.forward_loss(imgs, gts)
                loss = out["loss"]
                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError(f"Non-finite loss at epoch={epoch} step={step_idx}: {out}")
                (loss / float(group_size)).backward()

                ep_loss += float(loss.item())
                ep_tok += float(out["loss_token"].item())
                ep_pix += float(out["loss_pixel"].item())
                ep_acc += float(out["token_acc"].item())
                n_steps += 1

                if (step_idx + 1) % a.grad_accum == 0 or (step_idx + 1) == n_batches:
                    check_gradients_finite(model, where=f"epoch={epoch}/step={step_idx}: ")
                    cur_lr = poly_lr(a.lr, global_update, total_updates, warmup_updates)
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_update += 1

            cur_lr = optimizer.param_groups[0]["lr"]
            peak_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
            val_dice = val_iou = float("nan")

            if val_ds is not None and (epoch % a.eval_every == 0 or epoch == a.epochs or epoch == 1):
                val_m = evaluate_hard_dice(model, val_ds, device)
                val_dice = val_m["dice_mean"]
                val_iou = val_m["iou_mean"]
                if val_dice > best_val_dice:
                    best_val_dice = val_dice
                    best_epoch = epoch
                    payload = model.export_inference_checkpoint({
                        **provenance_meta,
                        "epoch": epoch,
                        "selection": "overfit_pilot" if a.overfit_n > 0 else "train_val_split_hard_dice",
                        "val_dice": val_dice,
                        "val_iou": val_iou,
                    })
                    _atomic_torch_save(payload, best_ckpt)

            if epoch % a.save_resume_every == 0 or epoch == a.epochs:
                _atomic_torch_save({
                    "epoch": epoch,
                    "backbone": model.backbone.backbone.state_dict(),
                    "decode_head": model.decode_head.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_val_dice": best_val_dice,
                    "best_epoch": best_epoch,
                    "global_update": global_update,
                    "identity": train_identity,
                    "rng": {"numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                }, resume_path)

            row = {
                "epoch": epoch,
                "lr": round(cur_lr, 8),
                "loss": round(ep_loss / max(1, n_steps), 5),
                "loss_token": round(ep_tok / max(1, n_steps), 5),
                "loss_pixel": round(ep_pix / max(1, n_steps), 5),
                "token_acc": round(ep_acc / max(1, n_steps), 5),
                "val_dice": "" if np.isnan(val_dice) else round(val_dice, 5),
                "val_iou": "" if np.isnan(val_iou) else round(val_iou, 5),
                "peak_vram_mb": round(peak_mb, 1),
                "elapsed_s": round(time.time() - t_start, 1),
            }
            writer.writerow(row)
            cf.flush()

            if epoch == 1 or epoch % a.eval_every == 0 or epoch == a.epochs:
                v_str = f"val_dice={100*val_dice:.2f}%" if not np.isnan(val_dice) else "val=skip"
                print(f"[epoch {epoch:4d}/{a.epochs}] loss={row['loss']:.4f} "
                      f"(tok={row['loss_token']:.4f} pix={row['loss_pixel']:.4f}) "
                      f"tok_acc={100*row['token_acc']:.1f}% {v_str} peak={peak_mb:.0f}MB ({row['elapsed_s']:.0f}s)")

    last_payload = model.export_inference_checkpoint({
        **provenance_meta,
        "epoch": a.epochs,
        "selection": "overfit_pilot" if a.overfit_n > 0 else "last_epoch",
        "best_epoch": best_epoch,
        "best_val_dice": best_val_dice,
    })
    _atomic_torch_save(last_payload, last_ckpt)
    if best_epoch < 0:   # no validation ever ran (val_fraction=0): best == last, explicitly
        last_payload_best = {**last_payload, "meta": {**last_payload.get("meta", {}), "selection": "last_epoch"}}
        _atomic_torch_save(last_payload_best, best_ckpt)

    manifest = {
        "status": "completed",
        **provenance_meta,
        "args": vars(a),
        "params": {
            "backbone": n_bb_params,
            "head_inference": n_hd_inf_params,
            "head_with_aux_pixel": n_hd_all_params,
            "total_inference_backbone_plus_head": n_bb_params + n_hd_inf_params,
        },
        "pretrained_backbone": {**file_identity(a.pretrained_backbone), **bb_info},
        "dalle_encoder": file_identity(enc_pkl),
        "dalle_decoder": file_identity(dec_pkl),
        "split_file": {"path": os.path.abspath(a.split_file), "sha256": split_sha},
        "best_epoch": best_epoch,
        "best_val_dice": best_val_dice,
        "best_ckpt": file_identity(best_ckpt),
        "last_ckpt": file_identity(last_ckpt),
        "peak_vram_mb": (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0,
        "elapsed_s": round(time.time() - t_start, 2),
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved checkpoints: best={best_ckpt} (epoch {best_epoch}, val_dice={100*best_val_dice:.2f}%), last={last_ckpt}")


if __name__ == "__main__":
    main()

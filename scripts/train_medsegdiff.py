"""Train MedSegDiff-V2 with the repo's own trainer (scripts/segmentation_train.py) on GET's split,
select the checkpoint like the team does, and resume correctly on Colab.

Training is MedSegDiff's code, unchanged, with its README settings (256 x 256, 128 channels,
learn_sigma, 1000 linear diffusion steps, lr 1e-4, EMA 0.9999); lr_anneal_steps = --max_steps also
stops training. The wrapper adds:

1. Team split and checkpoint selection (as for GSS, scripts/train_gss.py). The training folder holds
   only the FIT part of GET's train split; n_val = max(4, round(10%)) images (seed 0) are held out.
   Every time the trainer saves (--save_interval), the new EMA weights are scored on them with the
   exact test pipeline (get_ptq's DDIM sampler, --val_steps steps, seeded noise, mask resized to 224,
   >= 0.5, mean per-image hard Dice). The best is copied to best_ema.pt
   ("train_val_split_hard_dice"); the test split is never used.
2. Upstream resume bug. TrainLoop SAVES  emasavedmodel_<rate>_<step>.pt and optsavedmodel<step>.pt
   but on resume LOOKS FOR             ema_<rate>_<step>.pt          and opt<step>.pt.
   The names never match, so after a disconnect the EMA silently restarts from the raw weights and
   the optimizer state is lost. Before resuming, the newest files are renamed to the expected names.
3. Drive space. Each save writes model + EMA + optimizer and nothing is deleted. Only the newest
   complete set (each file checked to load) is kept, and it is deleted when training finishes
   (unless --keep_last); done.json then records completion, so a re-run does nothing.
4. setup_dist hard-codes MASTER_ADDR = 127.0.1.1 (loopback on Linux, unreachable on macOS); the
   wrapper pins it to 127.0.0.1, which is the same thing for this single-process run. The trainer
   also connects to a visdom server at import; a stub stands in (visdom isn't used).

  python scripts/train_medsegdiff.py --code_root ../MedSegDiff --data_dir ../GET/Dataset/busi \
      --split_file ../GET/Dataset/busi/busi_train_test_names.pkl --work_dir work/medsegdiff_v2/busi \
      --out checkpoints/medsegdiff_v2/busi --max_steps 40000
"""
import argparse
import glob
import json
import os
import re
import runpy
import shutil
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from get_ptq.adapters.medsegdiff_v2 import README_HPARAMS, MedSegDiffV2Adapter  # noqa: E402
from get_ptq.data import load_pair  # noqa: E402
from get_ptq.metrics import dice_iou  # noqa: E402
from get_ptq.multistage import to_eval_mask  # noqa: E402
from make_split_folders import make_train_folder  # noqa: E402

RATE = "0.9999"
BEST = "best_ema.pt"


def files_for(out, step):
    """{kind: path} for one step, accepting both the saved names and the names the loader expects."""
    pick = lambda *names: next((p for p in (os.path.join(out, n) for n in names) if os.path.isfile(p)), None)  # noqa: E731
    return {"model": pick(f"savedmodel{step:06d}.pt"),
            "ema": pick(f"emasavedmodel_{RATE}_{step:06d}.pt", f"ema_{RATE}_{step:06d}.pt"),
            "opt": pick(f"optsavedmodel{step:06d}.pt", f"opt{step:06d}.pt")}


def steps_on_disk(out):
    steps = set()
    for p in glob.glob(os.path.join(out, "*.pt")):
        m = re.search(r"(\d{6})\.pt$", p)
        if m:
            steps.add(int(m.group(1)))
    return sorted(steps)


def loads(path):
    try:
        torch.load(path, map_location="cpu", weights_only=False)
        return True
    except Exception as e:  # truncated by a disconnect
        print(f"  unreadable, ignoring: {os.path.basename(path)} ({type(e).__name__})")
        return False


def latest_complete(out):
    for s in reversed(steps_on_disk(out)):
        f = files_for(out, s)
        if all(f.values()) and all(loads(p) for p in f.values()):
            return s, f
    return None, None


def complete(step, a):
    """Has a checkpoint labelled `step` seen all --max_steps updates? Upstream's labels: a periodic
    save at loop index N holds N + 1 updates; the save after the loop holds exactly max_steps."""
    return step is not None and (step >= a.max_steps or (step == a.max_steps - 1 and step % a.save_interval == 0))


def prune(out, keep_step):
    for s in steps_on_disk(out):
        if s != keep_step:
            for p in glob.glob(os.path.join(out, f"*{s:06d}.pt")):
                os.remove(p)
                print(f"  removed old checkpoint {os.path.basename(p)}")


class Selector:
    """Scores each saved EMA checkpoint on the held-out names; keeps the best as best_ema.pt."""

    def __init__(self, a, val_names):
        self.a, self.val_names = a, val_names
        self.state_path = os.path.join(a.out, "selection.json")
        self.state = json.load(open(self.state_path)) if os.path.isfile(self.state_path) else \
            {"best_step": None, "best_val_dice": -1.0, "history": []}
        self.gts = [load_pair(a.data_dir, n)[1] for n in val_names]

    def score(self, ema_path):
        # the adapter replaces AttentionBlock.forward (for ONNX export); training must keep upstream's
        # gradient-checkpointed forward, so put it back afterwards
        sys.path.insert(0, os.path.abspath(self.a.code_root))
        from guided_diffusion import unet as gunet
        orig = gunet.AttentionBlock.forward
        try:
            with torch.no_grad():
                return self._score(ema_path)
        finally:
            gunet.AttentionBlock.forward = orig

    def _score(self, ema_path):
        a = self.a
        ad = MedSegDiffV2Adapter(a.code_root, ema_path, steps=a.val_steps, hparams=json.loads(a.hparams))
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        mods = {k: m.to(dev) for k, m in ad.load().items()}
        run = lambda stage, **f: mods[stage](*[f[n] for n in ad.input_spec(stage)])  # noqa: E731
        ds = []
        for i, (n, gt) in enumerate(zip(self.val_names, self.gts)):
            x = torch.from_numpy(ad.preprocess(a.data_dir, n)).to(dev)
            ex = {k: torch.from_numpy(v).to(dev) for k, v in ad.extras(200000 + i, a.seed).items()}
            ds.append(dice_iou(to_eval_mask(ad.infer(run, x, ex)), gt)[0])
        mods.clear()
        if dev == "cuda":
            torch.cuda.empty_cache()
        return float(np.mean(ds))

    def on_save(self, step):
        f = files_for(self.a.out, step)
        if f["ema"] is None or any(h["step"] == step for h in self.state["history"]):
            return
        if step == 0:  # upstream also saves right after the first update; not a trained model
            return
        d = self.score(f["ema"])
        improved = d > self.state["best_val_dice"]
        self.state["history"].append({"step": step, "val_dice": d})
        if improved:
            shutil.copyfile(f["ema"], os.path.join(self.a.out, BEST + ".tmp"))
            os.replace(os.path.join(self.a.out, BEST + ".tmp"), os.path.join(self.a.out, BEST))
            self.state.update(best_step=step, best_val_dice=d)
        self.state.update(selection="train_val_split_hard_dice", val_names=self.val_names,
                          val_steps=self.a.val_steps, seed=self.a.seed)
        with open(self.state_path + ".tmp", "w") as fh:
            json.dump(self.state, fh, indent=1)
        os.replace(self.state_path + ".tmp", self.state_path)
        print(f"step {step}: held-out val Dice (EMA, DDIM {self.a.val_steps}) {d:.4f}"
              f"{'  <- best' if improved else ''}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code_root", required=True, help="MedSegDiff checkout")
    ap.add_argument("--data_dir", required=True, help="GET-layout dataset folder")
    ap.add_argument("--split_file", required=True, help="GET's <dataset>_train_test_names.pkl")
    ap.add_argument("--work_dir", required=True, help="where the fit-only training folder is made")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_steps", type=int, default=40000)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save_interval", type=int, default=5000, help="also how often the val Dice is computed")
    ap.add_argument("--val_fraction", type=float, default=0.1)
    ap.add_argument("--val_steps", type=int, default=25, help="DDIM steps for selection (same as the PTQ runs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hparams", default="{}", help="JSON overrides of the README settings")
    ap.add_argument("--keep_last", action="store_true", help="keep the newest resume set after training")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    done = os.path.join(a.out, "done.json")
    step, f = latest_complete(a.out)
    if os.path.isfile(done):
        info = json.load(open(done))
        if info["max_steps"] >= a.max_steps:
            print(f"already trained ({info}); use {os.path.join(a.out, BEST)}")
            return
        if step is None:
            raise SystemExit(f"{a.out} finished at {info['max_steps']} steps and its resume state was deleted; "
                             "use a new --out folder to train longer")
        os.remove(done)

    train_dir = os.path.join(a.work_dir, "train_fit")
    _, val_names = make_train_folder(a.data_dir, a.split_file, train_dir, a.val_fraction, a.seed)
    assert val_names, "checkpoint selection needs --val_fraction > 0"
    sel = Selector(a, val_names)

    if step is not None:
        prune(a.out, step)
        sel.on_save(step)  # in case the run stopped between saving and scoring
        if complete(step, a):
            return finish(a, sel, done, step)
        # names the upstream loader looks for (see module docstring)
        for kind, want in (("ema", f"ema_{RATE}_{step:06d}.pt"), ("opt", f"opt{step:06d}.pt")):
            dst = os.path.join(a.out, want)
            if f[kind] != dst:
                os.replace(f[kind], dst)
        print(f"resuming from step {step} (weights, EMA and optimizer state)")
    else:
        print("starting from scratch")

    hp = dict(README_HPARAMS)
    hp.update(json.loads(a.hparams))
    hp.pop("in_ch", None)      # set by the training script for 2D custom data
    hp.pop("version", None)    # 'new' (V2) is the default
    argv = ["segmentation_train.py", "--data_name", "custom", "--data_dir", os.path.abspath(train_dir),
            "--out_dir", os.path.abspath(a.out), "--lr", str(a.lr), "--batch_size", str(a.batch_size),
            "--lr_anneal_steps", str(a.max_steps), "--save_interval", str(a.save_interval)]
    for k, v in hp.items():
        argv += [f"--{k}", str(v)]
    if step is not None:
        argv += ["--resume_checkpoint", files_for(a.out, step)["model"]]

    sys.modules.setdefault("visdom", types.SimpleNamespace(Visdom=lambda *x, **k: None))
    import torch.distributed as dist
    _init = dist.init_process_group

    def init_local(*args, **kw):
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        return _init(*args, **kw)
    dist.init_process_group = init_local

    code_root = os.path.abspath(a.code_root)
    sys.path.insert(0, code_root)
    from guided_diffusion import train_util
    _save = train_util.TrainLoop.save

    def save_and_select(self):
        _save(self)
        s = self.step + self.resume_step
        prune(a.out, s)
        sel.on_save(s)
    train_util.TrainLoop.save = save_and_select

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cwd = os.getcwd()
    os.chdir(code_root)
    sys.argv = argv
    try:
        runpy.run_path(os.path.join(code_root, "scripts", "segmentation_train.py"), run_name="__main__")
    finally:
        os.chdir(cwd)
    # upstream's run_loop returned normally: all --max_steps updates are done and saved
    step, _ = latest_complete(a.out)
    if not complete(step, a):
        raise SystemExit(f"newest checkpoint is step {step}, before --max_steps {a.max_steps}; run again to resume")
    finish(a, sel, done, step)


def finish(a, sel, done, step):
    sel.on_save(step)
    with open(done, "w") as fh:
        json.dump({"max_steps": a.max_steps, "best_step": sel.state["best_step"],
                   "best_val_dice": sel.state["best_val_dice"], "n_val": len(sel.val_names),
                   "selection": "train_val_split_hard_dice"}, fh)
    if not a.keep_last:
        prune(a.out, -1)
    print(f"done at step {step}; best held-out val Dice {sel.state['best_val_dice']:.4f} at step "
          f"{sel.state['best_step']}; use {os.path.join(a.out, BEST)}")


if __name__ == "__main__":
    main()

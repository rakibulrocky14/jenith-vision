"""
Jenith Vision — ImageNet-1K 50-Epoch Training Harness
=====================================================

Usage:
    python -m jenith_vision.train_in1k --config jenith_tiny --out runs/jenith_tiny --data-path /path/to/imagenet1k
"""

import argparse
import copy
import gc
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from jenith_vision import data as D
from jenith_vision import model as M
from jenith_vision import optim as O

DATA_PATH = os.environ.get("IMAGENET_DIR", "")
EPOCHS = 50
BATCH_SIZE = 128
GRAD_ACCUM_STEPS = 4
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
WARMUP_EPOCHS = 5
WARMUP_LR = 1e-6
MIN_LR = 1e-5
RANDAUG = (2, 9)
ERASING_P = 0.25
MIXUP_ALPHA, CUTMIX_ALPHA, MIX_PROB, MIX_SWITCH_PROB = 0.8, 1.0, 1.0, 0.5
MIX_OFF_FINAL_EPOCHS = 5
PROGRESSIVE_SCHEDULE = "128:10,160:16,192:10,224:14"
DROPOUT = DROP_PATH = 0.1
GRAD_CLIP = 1.0
CLEAN_TRAIN_SAMPLES = 5000
CLEAN_EVAL_EVERY = 5
SEED = 42
VAL_CACHE = ""
VAL_CACHE_Y = ""


def build_param_groups(model, weight_decay):
    """Decay matrices only (never 1-D params, stencils, or position parameters)."""
    raw = getattr(model, "_orig_mod", model)
    decay, no_decay = [], []
    for name, p in raw.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "stencil" not in name and "pos" not in name and "cls_token" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    n_decay = sum(p.numel() for p in decay)
    n_nodecay = sum(p.numel() for p in no_decay)
    print(
        f"[optimizer] AdamW param groups: decay={n_decay:,} params ({len(decay)} tensors), "
        f"no-decay={n_nodecay:,} params ({len(no_decay)} tensors)",
        flush=True,
    )
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], n_decay, n_nodecay


def parse_progressive(schedule, epochs):
    mapping, epoch = {}, 1
    for part in schedule.split(","):
        size, count = part.split(":")
        for _ in range(int(count)):
            mapping[epoch] = int(size)
            epoch += 1
    assert epoch - 1 == epochs, (epoch - 1, epochs)
    return mapping


@torch.no_grad()
def evaluate_u8(model, x_u8, y, fin, bs=250):
    model.eval()
    correct, loss, n = 0, 0.0, x_u8.shape[0]
    for i in range(0, n, bs):
        xb = fin(x_u8[i:i + bs].cuda(non_blocking=True), train=False)
        yb = y[i:i + bs].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(xb)
        out = out.float()
        correct += (out.argmax(1) == yb).sum().item()
        loss += nn.functional.cross_entropy(out, yb, reduction="sum").item()
    return 100.0 * correct / n, loss / n


@torch.no_grad()
def evaluate_loader(model, dl, fin):
    model.eval()
    correct, loss, n = 0, 0.0, 0
    for xb, yb in dl:
        xb = fin(xb.cuda(non_blocking=True), train=False)
        yb = yb.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(xb)
        out = out.float()
        correct += (out.argmax(1) == yb).sum().item()
        loss += nn.functional.cross_entropy(out, yb, reduction="sum").item()
        n += yb.numel()
    return 100.0 * correct / max(n, 1), loss / max(n, 1)


def main():
    ap = argparse.ArgumentParser(description="Jenith Vision ImageNet-1K 50-epoch trainer")
    ap.add_argument("--config", default="jenith_tiny", help="Model preset name (e.g. jenith_tiny, qH_cas, jenith_small)")
    ap.add_argument("--out", required=True, help="Output directory for checkpoints and training logs")
    ap.add_argument("--workers", type=int, default=10, help="DataLoader worker processes")
    ap.add_argument("--draft", type=int, default=1, help="Enable JPEG draft decoding (1=on, 0=exact torchvision PIL)")
    ap.add_argument("--micro", default="", help="size:k pairs for micro-batch splitting, e.g. 224:2")
    ap.add_argument("--smoke", action="store_true", help="4 short epochs (one per resolution) for smoke testing")
    ap.add_argument("--max-steps", type=int, default=0, help="Cap optimizer steps per epoch (0 = full epoch)")
    ap.add_argument("--optimizer", choices=("jenith", "adamw"), default="jenith", help="Optimizer family")
    ap.add_argument("--opt", default='{"unit_balance": 1.0}', help="JSON kwargs passed to JenithOpt")
    ap.add_argument("--data-path", default=DATA_PATH, help="ImageNet-1K root dir containing train/ and val/ (or $IMAGENET_DIR)")
    ap.add_argument("--val-cache", default=VAL_CACHE, help="Optional pre-decoded uint8 validation images .npy path")
    ap.add_argument("--val-cache-y", default=VAL_CACHE_Y, help="Optional validation labels .npy path")
    ap.add_argument("--smoke-batch", type=int, default=32, help="Micro-batch size when --smoke is set")
    ap.add_argument("--subset", default="", help="Optional newline-separated train relative paths for subset training")
    ap.add_argument("--drop-path", type=float, default=DROP_PATH, help="Stochastic depth rate")
    ap.add_argument("--wd", type=float, default=WEIGHT_DECAY, help="Weight decay on 2-D matrix parameters")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="Total training epochs")
    ap.add_argument("--schedule", default=PROGRESSIVE_SCHEDULE, help="Progressive resolution schedule, e.g. 128:10,160:16,192:10,224:14")
    ap.add_argument("--warmup-epochs", type=int, default=WARMUP_EPOCHS, help="Linear LR warmup epochs")
    ap.add_argument("--mix-off", type=int, default=MIX_OFF_FINAL_EPOCHS, help="Disable Mixup/CutMix for the final N epochs")
    ap.add_argument("--seed", type=int, default=SEED, help="Random seed")
    ap.add_argument("--plan", action="store_true", help="Write epoch/LR schedule to plan.json and exit")
    ap.add_argument("--stop-after", type=int, default=0, help="Stop cleanly after completing epoch N (0 = run all)")
    ap.add_argument("--randaug-mag", type=int, default=RANDAUG[1], help="RandAugment magnitude")
    ap.add_argument("--erasing", type=float, default=ERASING_P, help="Random erasing probability")
    a = ap.parse_args()

    if not a.data_path:
        ap.error("--data-path is required (or set the IMAGENET_DIR environment variable)")

    seed = a.seed
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    epochs, schedule, warm_epochs, mix_off = a.epochs, a.schedule, a.warmup_epochs, a.mix_off
    randaug = (RANDAUG[0], a.randaug_mag)
    bsz = BATCH_SIZE
    if a.smoke:
        epochs, schedule, warm_epochs, mix_off = 4, "128:1,160:1,192:1,224:1", 1, 1
        a.max_steps = a.max_steps or 40
        bsz = a.smoke_batch
    progressive = parse_progressive(schedule, epochs)
    split_micro = {int(k): int(v) for k, v in (kv.split(":") for kv in a.micro.split(",") if kv)}

    train_samples, classes = D.scan(a.data_path, "train", cache=os.path.join(a.data_path, "train_files.pkl"))
    val_samples, _ = D.scan(a.data_path, "val", cache=os.path.join(a.data_path, "val_files.pkl"))
    if a.subset:
        keep = set(l.strip() for l in open(a.subset) if l.strip())
        train_dir = os.path.join(a.data_path, "train")
        train_samples = [s for s in train_samples if os.path.relpath(s[0], train_dir) in keep]
        assert len(train_samples) == len(keep), (len(train_samples), len(keep))
    num_classes = len(classes)
    n_train = len(train_samples)
    micro_per_epoch = n_train // bsz
    steps_per_epoch = micro_per_epoch // GRAD_ACCUM_STEPS
    if a.max_steps:
        steps_per_epoch = min(steps_per_epoch, a.max_steps)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(steps_per_epoch * warm_epochs, 1)

    def lr_at(step):
        if step < warmup_steps:
            return WARMUP_LR + (LEARNING_RATE - WARMUP_LR) * step / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return MIN_LR + (LEARNING_RATE - MIN_LR) * (1 + math.cos(math.pi * progress)) / 2

    if a.plan:
        plan = []
        for e in range(1, epochs + 1):
            g0 = (e - 1) * steps_per_epoch
            plan.append(dict(
                epoch=e, size=progressive[e], mix=not (mix_off and e > epochs - mix_off),
                lr_first=lr_at(g0), lr_last=lr_at(g0 + steps_per_epoch - 1),
            ))
        with open(os.path.join(a.out, "plan.json"), "w") as f:
            json.dump(dict(epochs=epochs, schedule=schedule, plan=plan), f, indent=1)
        return

    fin = D.GpuFinish("cuda", erasing_p=a.erasing, seed=seed)
    use_val_cache = bool(a.val_cache and a.val_cache_y and os.path.exists(a.val_cache) and os.path.exists(a.val_cache_y))
    val_x = val_y = None
    if use_val_cache:
        val_x = torch.from_numpy(np.load(a.val_cache))
        val_y = torch.from_numpy(np.load(a.val_cache_y).astype(np.int64))
    g = torch.Generator().manual_seed(seed)
    clean_idx = torch.randperm(n_train, generator=g)[:CLEAN_TRAIN_SAMPLES].tolist()
    clean_ds = D.EvalSet([train_samples[i] for i in clean_idx])

    model = M.build_jenith_vision(
        a.config, num_classes=num_classes, img_size=224, dropout=DROPOUT, drop_path=a.drop_path
    ).cuda()
    found, _ = M.check_rules(model)
    assert not found, found
    nparams = sum(p.numel() for p in model.parameters())
    gmacs = M.count_macs(model) / 1e9
    print(f"[model] {a.config}: {nparams / 1e6:.2f} M params, {gmacs:.3f} GMACs @ 224; prohibited: none", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_decay = min(0.99995, max(0.99, 1.0 - 1.0 / (2 * steps_per_epoch)))
    ema_params, src_params = list(ema_model.parameters()), list(model.parameters())
    ema_bufs, src_bufs = list(ema_model.buffers()), list(model.buffers())

    @torch.no_grad()
    def ema_update():
        torch._foreach_mul_(ema_params, ema_decay)
        torch._foreach_add_(ema_params, src_params, alpha=1.0 - ema_decay)
        for eb, sb in zip(ema_bufs, src_bufs):
            eb.copy_(sb)

    from jenith_vision.kernels import TrainStep, set_fused
    from jenith_vision.kernels.patch4 import patch_jenith34
    patch_jenith34(model, m2="kernel")
    patch_jenith34(ema_model, m2="kernel")

    if a.optimizer == "adamw":
        groups, n_decay, n_nodecay = build_param_groups(model, a.wd)
        optimizer = torch.optim.AdamW(
            groups, lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8, fused=True, capturable=True,
        )
        opt_meta = dict(name="AdamW", lr=LEARNING_RATE, wd=a.wd, n_decay=n_decay, n_no_decay=n_nodecay)
    else:
        optimizer = O.JenithOpt(model, lr=LEARNING_RATE, weight_decay=a.wd, **json.loads(a.opt))
        opt_meta = dict(name="JenithOpt", **json.loads(a.opt))
    for grp in optimizer.param_groups:
        grp.setdefault("peak_lr", float(grp["lr"]))

    crit_each = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING, reduction="none")

    def loss_fn(m, x, ya, yb, lam):
        out = m(x)
        o = out.float()
        return (lam * crit_each(o, ya) + (1 - lam) * crit_each(o, yb)).mean(), out.argmax(1)

    steps = {}

    def get_step(k):
        if k not in steps:
            steps[k] = TrainStep(
                model, optimizer, loss_fn=loss_fn, clip_grad=GRAD_CLIP, post_step=ema_update, accum_steps=k
            )
        return steps[k]

    state_path = os.path.join(a.out, "state_last.pth")
    hist_path = os.path.join(a.out, "history.json")
    history, start_epoch, best_acc, train_s = [], 1, 0.0, 0.0
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"])
        ema_model.load_state_dict(st["ema"])
        optimizer.load_state_dict(st["optimizer"])
        for grp in optimizer.param_groups:
            grp.setdefault("peak_lr", LEARNING_RATE)
            if torch.is_tensor(grp["lr"]):
                grp["lr"] = float(grp["lr"].item())
        fin.gen.set_state(st["fin_gen"].cpu())
        random.setstate(st["py_random"])
        np.random.set_state(st["np_random"])
        torch.set_rng_state(st["torch_rng"].cpu())
        history, start_epoch, best_acc, train_s = st["history"], st["epoch"] + 1, st["best_acc"], st["train_s"]
        del st

    meta = dict(
        config=a.config, params=nparams, gmacs=gmacs, optimizer=opt_meta,
        gpu=torch.cuda.get_device_name(0), n_train=n_train,
    )

    def save(epoch, row=None):
        if row is not None:
            history.append(row)
        with open(hist_path + ".tmp", "w") as f:
            json.dump(dict(meta, history=history, best_acc=best_acc, train_hours=train_s / 3600), f, indent=1)
        os.replace(hist_path + ".tmp", hist_path)
        torch.save(
            dict(
                config=a.config, optimizer_name=a.optimizer, steps_per_epoch=steps_per_epoch, epoch=epoch,
                model=model.state_dict(), ema=ema_model.state_dict(), optimizer=optimizer.state_dict(),
                fin_gen=fin.gen.get_state(), py_random=random.getstate(), np_random=np.random.get_state(),
                torch_rng=torch.get_rng_state(), history=history, best_acc=best_acc, train_s=train_s,
            ),
            state_path + ".tmp",
        )
        os.replace(state_path + ".tmp", state_path)

    train_loader, current_size, step_fn = None, None, None
    for epoch in range(start_epoch, epochs + 1):
        size = progressive[epoch]
        if size != current_size:
            del train_loader
            step_fn = None
            steps.clear()
            gc.collect()
            torch.cuda.empty_cache()
            ds = D.TrainSet(train_samples, size, draft=bool(a.draft), randaug=randaug)
            gl = torch.Generator().manual_seed(seed * 1000 + epoch)
            train_loader = D.loader(ds, bsz, a.workers, True, True, generator=gl)
            current_size = size
        mix_prob = 0.0 if (mix_off and epoch > epochs - mix_off) else MIX_PROB
        k_split = split_micro.get(size, 1)
        step_fn = get_step(GRAD_ACCUM_STEPS * k_split)
        model.train()
        loss_acc = torch.zeros((), device="cuda")
        correct = torch.zeros((), device="cuda", dtype=torch.long)
        seen, n_micro, opt_steps = 0, 0, 0
        gstep = (epoch - 1) * steps_per_epoch
        t_ep = time.time()
        for images, targets in train_loader:
            if n_micro % GRAD_ACCUM_STEPS == 0:
                if opt_steps >= steps_per_epoch:
                    break
                fac = lr_at(gstep + opt_steps) / LEARNING_RATE
                for grp in optimizer.param_groups:
                    grp["lr"] = grp["peak_lr"] * fac
            x = fin(images.cuda(non_blocking=True), train=True)
            y = targets.cuda(non_blocking=True)
            x, ya, yb, lam = D.mix_batch(x, y, mix_prob, MIX_SWITCH_PROB, MIXUP_ALPHA, CUTMIX_ALPHA)
            lam_t = torch.full((x.shape[0],), float(lam), device="cuda")
            Bm = x.shape[0] // k_split
            for j in range(k_split):
                sl = slice(j * Bm, (j + 1) * Bm)
                l_j, p_j = step_fn(x[sl], ya[sl], yb[sl], lam_t[sl])
                loss_acc += l_j / k_split
                correct += (p_j == (ya[sl] if lam >= 0.5 else yb[sl])).sum()
            seen += x.shape[0]
            n_micro += 1
            if n_micro % GRAD_ACCUM_STEPS == 0:
                opt_steps += 1
        torch.cuda.synchronize()
        sec = time.time() - t_ep
        train_s += sec
        if not math.isfinite(loss_acc.item()):
            print(f"[epoch {epoch}] NON-FINITE LOSS: stopping", flush=True)
            sys.exit(3)
        row = dict(
            epoch=epoch, train_size=size, mix=bool(mix_prob),
            train_loss=loss_acc.item() / max(n_micro, 1),
            train_acc=100.0 * correct.item() / max(seen, 1),
            lr=lr_at(gstep + max(opt_steps - 1, 0)), sec=round(sec, 1), img_s=round(seen / sec),
        )
        ev_bs = 50 if a.smoke else 250
        if use_val_cache:
            ev_n = 2000 if a.smoke else val_x.shape[0]
            row["test_acc"], row["test_loss"] = evaluate_u8(model, val_x[:ev_n], val_y[:ev_n], fin, bs=ev_bs)
            row["ema_acc"], row["ema_loss"] = evaluate_u8(ema_model, val_x[:ev_n], val_y[:ev_n], fin, bs=ev_bs)
        else:
            vl_ep = D.loader(
                D.EvalSet(val_samples[:2000] if a.smoke else val_samples),
                ev_bs, min(a.workers, 8), False, False,
            )
            row["test_acc"], row["test_loss"] = evaluate_loader(model, vl_ep, fin)
            row["ema_acc"], row["ema_loss"] = evaluate_loader(ema_model, vl_ep, fin)
            del vl_ep
        if epoch % CLEAN_EVAL_EVERY == 0 or epoch == epochs:
            cl = D.loader(
                clean_ds if not a.smoke else torch.utils.data.Subset(clean_ds, range(200)),
                ev_bs, min(a.workers, 6), False, False,
            )
            row["clean_train_acc"] = evaluate_loader(model, cl, fin)[0]
            del cl
        tracked = max(row["test_acc"], row["ema_acc"])
        if tracked > best_acc:
            best_acc = tracked
            torch.save(
                dict(epoch=epoch, model_state_dict=model.state_dict(), ema_state_dict=ema_model.state_dict(),
                     config=a.config, row=row),
                os.path.join(a.out, "best.pth.tmp"),
            )
            os.replace(os.path.join(a.out, "best.pth.tmp"), os.path.join(a.out, "best.pth"))
        save(epoch, row)
        if epochs == EPOCHS and epoch in (36, 45):
            shutil.copyfile(state_path, os.path.join(a.out, f"state_ep{epoch}.pth"))
        print(
            f"Epoch {epoch}: size={size} loss={row['train_loss']:.4f} test={row['test_acc']:.2f}% "
            f"ema={row['ema_acc']:.2f}% best={best_acc:.2f}% {row['img_s']} img/s",
            flush=True,
        )
        if a.stop_after and epoch >= a.stop_after:
            return

    del train_loader
    final = dict(history[-1]) if history else {}
    vl = D.loader(D.EvalSet(val_samples[:1000] if a.smoke else val_samples), 50 if a.smoke else 250, min(a.workers, 8), False, False)
    for tag, mdl in (("raw", model), ("ema", ema_model)):
        final[f"{tag}_fused_loader"] = evaluate_loader(mdl, vl, fin)[0]
        set_fused(mdl, False)
        final[f"{tag}_reference_loader"] = evaluate_loader(mdl, vl, fin)[0]
        set_fused(mdl, True)
    torch.save(
        dict(model_state_dict=model.state_dict(), ema_state_dict=ema_model.state_dict(), config=a.config, final=final),
        os.path.join(a.out, "final.pth"),
    )
    with open(os.path.join(a.out, "final.json"), "w") as f:
        json.dump(dict(meta, final=final, best_acc=best_acc, train_hours=train_s / 3600, history=history), f, indent=1)
    print(
        f"COMPLETE {a.config}: ref raw {final['raw_reference_loader']:.2f} / EMA {final['ema_reference_loader']:.2f} | "
        f"{train_s / 3600:.2f} h",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Automatic device detection and path selection: one entry point, no flags.

    import jenith_vision.kernels as jenith_kernels
    model = jenith_vision.kernels.optimize(model)            # detects the GPU, picks kernels / tables / paths, logs one line
    step = jenith_vision.kernels.TrainStep(model, optimizer, loss_fn=..., accum_steps=4)     # training (CUDA graph)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(images)                         # inference: lean path, graphs and batch slicing as chosen

What `optimize` decides, and from what:
  device        compute capability (sm_90 Hopper, sm_100 data-centre Blackwell, sm_120 consumer Blackwell, older),
                SM count, memory, name (`detect()`)
  tuning table  the GPU's own table, else its architecture family's, else built-in defaults (triton_ops.FAMILY_TABLE)
  training      per-block Functions or stage-level Functions (fused5): entry "train_path|<width>" of the table
  inference     lean path (infer5) or the round-4 path with cuBLAS products: "infer_path|<width>";
                one CUDA graph per input shape or eager launches: "infer_graph|<width>";
                batches whose token maps pass 2^31 elements are sliced automatically (same logits)
  arithmetic    bf16 residual stream under bf16 autocast (the arithmetic the models were trained with)
  fallback      no CUDA, no Triton, an unsupported model or a failed self-check: the model is returned running its
                own PyTorch forward, and the log line says why
The "…|<width>" entries are measured, not guessed: `optimize(model, calibrate=True)` (or $JENITH_CALIBRATE=1) times the
inference alternatives once on this GPU with this model's widths (under a minute) and stores them in the GPU's
table, so later runs just read them. `self_check=True` (or $JENITH_SELF_CHECK=1) compares logits and every gradient of
the kernel path with the model's own forward on a random batch before the model is handed back.
"""
import json
import os
import time

import torch

FAMILIES = {8: "Ampere / Ada (sm_8x)", 9: "Hopper (sm_90)", 10: "data-centre Blackwell (sm_100)",
            12: "consumer Blackwell (sm_120)"}
LOG = []


def _say(msg, verbose=True):
    LOG.append(msg)
    if verbose:
        print("[jenith_vision.kernels] " + msg, flush=True)


def detect():
    """What the library knows about the device it runs on."""
    if not torch.cuda.is_available():
        return dict(cuda=False)
    p = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    d = dict(cuda=True, name=p.name, capability=f"sm_{cap[0]}{cap[1]}", major=cap[0], sms=p.multi_processor_count,
             memory_GB=round(p.total_memory / 2 ** 30, 1), family=FAMILIES.get(cap[0], "unknown architecture"))
    try:
        from . import triton_ops as T
        d["triton"], d["table"] = True, T.TUNED_SOURCE
    except Exception as e:   # noqa: BLE001
        d["triton"], d["triton_error"] = False, repr(e)[:160]
    return d


def _c0(model):
    return int(model.__dict__["_zk"]["plan"][0]["blocks"][0].block.norm1.weight.numel())


def _entry(name, c0):
    from . import triton_ops as T
    return T.TUNED.get((name, c0), T.TUNED.get((name, 0)))


def choices(model):
    """The table's path choices for this model's widths (defaults where nothing was measured)."""
    from . import h100 as _H
    from . import hb_ext as _HB
    c0 = _c0(model)
    tp, ip, ig = _entry("train_path", c0), _entry("infer_path", c0), _entry("infer_graph", c0)
    if _H.enabled() and _HB.is_hopper_or_newer():
        return dict(train_round=5, infer_round=5,
                    infer_graph=bool((ig or {}).get("on", True)), measured=True)
    return dict(train_round=int((tp or {}).get("round", 5)), infer_round=int((ip or {}).get("round", 5)),
                infer_graph=bool((ig or {}).get("on", True)), measured=bool(tp and ip and ig))


def _apply(model, ch):
    from .fused5 import patch_train5
    from .infer5 import patch_infer5
    patch_train5(model, on=ch["train_round"] == 5)
    patch_infer5(model, lean=ch["infer_round"] == 5, auto_graph=ch["infer_graph"])


def _rate(fn, n, B):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return n * B / (time.perf_counter() - t0)


def calibrate(model, size=224, verbose=True):
    """Time the inference alternatives on this GPU for this model (synthetic batch) and store the winners in the
    GPU's tuning table (used automatically by subsequent runs)."""
    from . import triton_ops as T
    from .infer5 import patch_infer5
    import gc
    info = detect()
    mem = info["memory_GB"]
    Bi, Bt = (1024, 256) if mem >= 40 else ((512, 128) if mem >= 20 else (128, 64))
    dev = next(model.parameters()).device
    was_training = model.training
    st = model.__dict__["_zk"]
    res = {}
    x = torch.randn(Bi, 3, size, size, device=dev)
    model.eval()
    for lean in (True, False):
        for graph in (False, True):
            patch_infer5(model, lean=lean, auto_graph=graph)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(5):
                    model(x)
                res[("infer", lean, graph)] = _rate(lambda: model(x), 12, Bi)
            st["autograph"] = None                       # drop the graph (it owns one batch of activations)
            gc.collect()
            torch.cuda.empty_cache()
    del x
    patch_infer5(model, lean=True, auto_graph=False)
    gc.collect()
    torch.cuda.empty_cache()
    model.train(was_training)
    bi = max((k for k in res if k[0] == "infer"), key=lambda k: res[k])
    # a CUDA graph is kept only if it is worth more than 2% (it holds one batch of activations)
    graph_on = res[("infer", bi[1], True)] > 1.02 * res[("infer", bi[1], False)]
    c0 = _c0(model)
    stamp = time.strftime("%Y-%m-%d")
    note = (f"{info['name']}, {stamp}, {size} px, inference batch {Bi}: lean {res[('infer', True, False)]:.0f} / lean+graph "
            f"{res[('infer', True, True)]:.0f} / round 4 {res[('infer', False, False)]:.0f} / round 4+graph "
            f"{res[('infer', False, True)]:.0f} img/s")
    new = {f"infer_path|{c0}": {"round": 5 if bi[1] else 4, "note": note}, f"infer_graph|{c0}": {"on": bool(graph_on)}}
    path = T.tuned_path()
    tab = {}
    if path and os.path.exists(path):
        tab = json.load(open(path))
    elif T.TUNED_SOURCE.startswith("family:"):            # first table of this GPU model: start from its family's
        src = os.path.join(os.path.dirname(path), T.TUNED_SOURCE.split(":", 1)[1])
        tab = {k: dict(v, family=os.path.basename(src)) for k, v in json.load(open(src)).items()}
    tab.update(new)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(tab, open(path, "w"), indent=1, sort_keys=True)
    except OSError as e:
        _say(f"calibration measured but not stored ({e}); set $JENITH_TUNED to a writable file", verbose)
    for k, v in new.items():
        name, w = k.split("|")
        T.TUNED[(name, int(w))] = v
    _say("calibrated: " + note, verbose)
    return {f"{k[0]}:{k[1:]}": round(v, 1) for k, v in res.items()}


def self_check(model, size=128, batch=4, verbose=True):
    """Kernel path against the model's own forward on a random batch: logits and every parameter gradient
    (bf16 autocast, eval mode so nothing is random). Returns the errors and `ok`."""
    import torch.nn.functional as F
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    x = torch.randn(batch, 3, size, size, device=dev)
    y = torch.randint(0, 10, (batch,), device=dev)
    st = model.__dict__["_zk"]

    def run(enabled):
        st["enabled"] = enabled
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
            F.cross_entropy(out.float(), y).backward()
        return out.detach().float(), {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
    try:
        ro, rg = run(False)
        ko, kg = run(True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            io = model(x).float()
    finally:
        st["enabled"] = True
        model.zero_grad(set_to_none=True)
        model.train(was_training)
    num = sum((rg[n] - kg[n]).norm().item() ** 2 for n in rg if n in kg)
    den = sum(rg[n].norm().item() ** 2 for n in rg)
    scale = max(float(ro.abs().max()), 1e-6)
    r = dict(logits_rel=float((ro - ko).abs().max()) / scale, infer_logits_rel=float((ro - io).abs().max()) / scale,
             grad_rel=(num / max(den, 1e-30)) ** 0.5, missing=len(set(rg) ^ set(kg)))
    r["ok"] = bool(r["logits_rel"] < 0.25 and r["infer_logits_rel"] < 0.25 and r["grad_rel"] < 0.15 and r["missing"] == 0)
    _say(f"self-check {'passed' if r['ok'] else 'FAILED'}: logits {r['logits_rel']:.3f} (training path) / "
         f"{r['infer_logits_rel']:.3f} (inference path) of the logit scale, gradients {r['grad_rel']:.3f} relative, "
         f"{r['missing']} gradients missing (bf16 rounding level is about 0.03)", verbose)
    return r


def optimize(model, calibrate=None, self_check=None, tune_seconds=0, verbose=True):
    """Route `model` (a Jenith V3.3 / V3.4 network) through the fastest verified path for the GPU it is on.
    Returns the model; never raises for an unsupported device or model (it then runs its own PyTorch forward)."""
    do_cal = (os.environ.get("JENITH_CALIBRATE", os.environ.get("ZK_CALIBRATE", "0")) == "1") if calibrate is None else bool(calibrate)
    do_chk = (os.environ.get("JENITH_SELF_CHECK", os.environ.get("ZK_SELF_CHECK", "0")) == "1") if self_check is None else bool(self_check)
    info = detect()
    base = getattr(model, "_orig_mod", model)
    if not info.get("cuda"):
        _say("no CUDA device: stock PyTorch forward", verbose)
        return model
    head = f"{info['name']} ({info['capability']}, {info['family']}, {info['sms']} SMs, {info['memory_GB']:.0f} GB)"
    if not info.get("triton"):
        _say(f"{head}: Triton is not available ({info.get('triton_error')}): stock PyTorch forward", verbose)
        return model
    if not next(base.parameters()).is_cuda:
        _say(f"{head}: the model is on the CPU: stock PyTorch forward (move it to the GPU first)", verbose)
        return model
    try:
        from . import triton_ops as T
        from . import triton_ops4 as O4
        from .patch4 import patch_jenith34
        if base.__dict__.get("_zk") is None:
            patch_jenith34(base, m2="kernel", strict=True)
        O4.set_stream("bf16")
        if tune_seconds:
            _say("live tile autotuning requires pre-tuned tables in kernels/tuned/ or calibrate=True; skipping tune_seconds", verbose)
        ch = choices(base)
        if do_cal:
            globals()["calibrate"](base, verbose=verbose)
            ch = choices(base)
        _apply(base, ch)
        _say(f"{head}: table {T.TUNED_SOURCE}{'' if ch['measured'] else ' (path choices not measured on this GPU: defaults)'} | "
             f"training: {'stage-level' if ch['train_round'] == 5 else 'per-block'} kernels (use TrainStep for the CUDA graph) | "
             f"inference: {'lean path' if ch['infer_round'] == 5 else 'round-4 path (cuBLAS products)'}"
             f"{' + CUDA graph per input shape' if ch['infer_graph'] else ''}, large batches sliced on demand | bf16 stream", verbose)
        if do_chk:
            r = globals()["self_check"](base, verbose=verbose)
            if not r["ok"]:
                base.__dict__["_zk"]["enabled"] = False
                _say("kernel path switched off for this model: stock PyTorch forward", verbose)
    except Exception as e:   # noqa: BLE001
        st = base.__dict__.get("_zk")
        if st is not None:
            st["enabled"] = False
        _say(f"{head}: kernel path not available for this model ({type(e).__name__}: {str(e)[:160]}): stock PyTorch forward", verbose)
    return model

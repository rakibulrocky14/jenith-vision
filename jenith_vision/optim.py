"""
Jenith Vision Update Rules (`JenithOpt`)
========================================

Per-parameter-type steepest-descent optimizer for Jenith Vision:
  - Dense per-token matrices (`mix`: GLU `fc1`/`fc2`, `step_mix`, `embed`/`merge`):
    orthogonalized Nesterov momentum (Newton-Schulz polar factor) with unit-balanced
    hidden-unit scaling (`unit_balance=1.0`), eliminating hidden-unit collapse.
  - Optional Fourier-phase rule for 9-tap stencils (`stencil_rule="fourier"`).
  - Fused AdamW for norms, biases, LayerScale, position tables, FiLM, and classifier heads.

CUDA-graph capturable (zero host synchronization) and compatible with `jenith_vision.kernels.TrainStep`.
"""

import math
import torch

_NS_QUINTIC = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)

_TAPS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

FINE_TYPES = (
    "embed", "merge", "stencil", "step_mix", "film", "fc1", "fc2",
    "norm_w", "norm_b", "ls1", "ls2", "bias", "pos", "head",
)


def jenith_param_types(model):
    """Map parameter name -> coarse optimizer parameter type."""
    out = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "stencil" in name:
            t = "stencil"
        elif "pos" in name:
            t = "pos"
        elif p.ndim < 2:
            t = "vec"
        elif "global_mod" in name or "gate_proj" in name or "global_proj" in name:
            t = "film"
        elif name.startswith(("head_fc", "head_proj", "aux_fc", "head_expand")):
            t = "head"
        else:
            t = "mix"
        out[name] = t
    return out


def fine_type(name, p):
    """Finer parameter typing for diagnostics and per-type LR multipliers."""
    if "stencil" in name:
        return "stencil"
    if "pos" in name:
        return "pos"
    if name.endswith(".ls1") or name.endswith(".ls2"):
        return name[-3:]
    if name.startswith(("head_fc", "head_proj", "aux_fc", "head_expand")):
        return "head" if p.ndim >= 2 else "bias"
    if "norm" in name and p.ndim < 2:
        return "norm_w" if name.endswith("weight") else "norm_b"
    if p.ndim < 2:
        return "bias"
    if "global_mod" in name or "gate_proj" in name or "global_proj" in name:
        return "film"
    for k in ("fc1", "fc2", "step_mix"):
        if k in name:
            return k
    return "embed" if name.startswith("patch_embed") else "merge"


def baseline_groups(model, wd):
    """Standard AdamW groups: decay on matrices only (not stencil, not pos, not 1-D)."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 and "stencil" not in n and "pos" not in n else no_decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def _count(ps):
    return int(sum(p.numel() for p in ps))


def newton_schulz(G, steps=5, eps=1e-7, dtype=torch.bfloat16):
    """Polar factor U V^T of every matrix in G (K, m, n) via quintic Newton-Schulz."""
    if dtype == torch.float16:
        X = (G / G.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-30)).to(dtype)
    else:
        X = G.to(dtype)
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT
    if dtype != torch.float16:
        X = X / X.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    for a, b, c in (_NS_QUINTIC[:steps] if steps <= 5 else _NS_QUINTIC + (_NS_QUINTIC[-1],) * (steps - 5)):
        A = X @ X.mT
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)
    return X.mT if tall else X


def wiener_polar(G, tau, steps=5, dtype=torch.bfloat16):
    """Noise-aware polar factor G (G^T G + tau^2 I)^(-1/2) via augmented Newton-Schulz."""
    X = G.float()
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT
    a, b = X.shape[-2:]
    tau = tau.float().reshape(-1, 1, 1)
    nrm = (X.pow(2).sum(dim=(-2, -1), keepdim=True) + a * tau * tau).sqrt().clamp_min(1e-30)
    eye = torch.eye(a, device=X.device, dtype=X.dtype).expand(X.shape[0], a, a)
    X = (torch.cat([X, eye * tau], dim=-1) / nrm).to(dtype)
    for ca, cb, cc in (_NS_QUINTIC[:steps] if steps <= 5 else _NS_QUINTIC + (_NS_QUINTIC[-1],) * (steps - 5)):
        A = X @ X.mT
        B = torch.baddbmm(A, A, A, beta=cb, alpha=cc)
        X = torch.baddbmm(X, B, X, beta=ca, alpha=1.0)
    X = X[..., :b]
    return X.mT if tall else X


def _dft9(device, dtype=torch.float32):
    """Real 9x9 matrices (cos, sin) of the 3x3 DFT in Jenith tap order."""
    cos = torch.zeros(9, 9, dtype=torch.float64)
    sin = torch.zeros(9, 9, dtype=torch.float64)
    f = 0
    for u in range(3):
        for v in range(3):
            for k, (dy, dx) in enumerate(_TAPS):
                ang = 2.0 * math.pi * (u * dy + v * dx) / 3.0
                cos[f, k], sin[f, k] = math.cos(ang), math.sin(ang)
            f += 1
    return cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype)


def fourier_phase(M, cos, sin, eps=1e-12):
    """Set every 3x3 DFT coefficient of columns of M (9, n) to unit modulus."""
    re = cos @ M
    im = sin @ M
    inv = torch.rsqrt(re * re + im * im + eps)
    return (cos.t() @ (re * inv) + sin.t() @ (im * inv)) / 9.0


class JenithOpt:
    """Per-parameter-type update rule for Jenith Vision (batched Newton-Schulz + fused AdamW)."""

    def __init__(
        self,
        model,
        lr=3e-3,
        weight_decay=0.05,
        lr_mix=None,
        lr_stencil=None,
        lr_adam=None,
        wd_mix=None,
        matrix_types=("mix",),
        stencil_rule="adam",
        glu_split=False,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        rms=0.2,
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=True,
        ns_dtype=torch.bfloat16,
        hyper=None,
        cwd=False,
        normuon=False,
        wd_couple=False,
        blend=None,
        snr=None,
        adamuon=None,
        matrix_rule="muon",
        soap=None,
        wiener=None,
        lr_mult=None,
        mom_sched=None,
        mom_max=0.999,
        mom_ref=0.0,
        unit_balance=None,
        ub_beta=0.95,
        ub_max=1e3,
        embed_rule=None,
        embed_metric=None,
        embed_pow=0.5,
        embed_names=("patch_embed.proj.weight",),
    ):
        self.unit_balance = None if unit_balance is None else float(unit_balance)
        self.ub_beta, self.ub_max = float(ub_beta), float(ub_max)
        if embed_rule not in (None, "adam", "metric"):
            raise ValueError(f"unknown embed_rule {embed_rule!r}")
        self.embed_rule, self.embed_pow = embed_rule, float(embed_pow)
        embed_names = tuple(embed_names)
        self.wiener = None if wiener is None else float(wiener)
        self.mom_sched = None if mom_sched is None else float(mom_sched)
        self.mom_max = float(mom_max)
        self.lr_mult = dict(lr_mult or {})
        self.hyper_match = hyper == "match"
        hyper = 1.0 if self.hyper_match else hyper
        self.adamuon = None if adamuon is None else float(adamuon)
        self.matrix_rule = matrix_rule
        soap = dict(soap or {})
        self.hyper = None if hyper is None else float(hyper)
        self.cwd, self.normuon, self.wd_couple = bool(cwd), bool(normuon), bool(wd_couple)
        self.blend = None if blend is None else float(blend)
        self.snr = None if snr is None else float(snr)
        types = jenith_param_types(model)
        named = dict(model.named_parameters())
        lr_mix = lr if lr_mix is None else lr_mix
        lr_stencil = lr if lr_stencil is None else lr_stencil
        lr_adam = lr if lr_adam is None else lr_adam
        wd_mix = weight_decay if wd_mix is None else wd_mix
        self.momentum, self.nesterov, self.ns_steps, self.rms = (
            float(momentum), bool(nesterov), int(ns_steps), float(rms)
        )
        self.ns_dtype = getattr(torch, ns_dtype) if isinstance(ns_dtype, str) else ns_dtype
        self.glu_split = bool(glu_split)
        self.stencil_rule = stencil_rule
        mats = [n for n, t in types.items() if t in matrix_types]
        embed_adam = [n for n in mats if n in embed_names] if embed_rule == "adam" else []
        mats = [n for n in mats if n not in embed_adam]
        sten = [n for n, t in types.items() if t == "stencil"] if stencil_rule in ("fourier", "soap") else []
        rest_decay = [n for n, t in types.items() if t in ("mix", "film", "head") and t not in matrix_types] + embed_adam
        rest_plain = [n for n, t in types.items() if t in ("vec", "pos") or (t == "stencil" and not sten)]
        dev = next(model.parameters()).device
        cuda = dev.type == "cuda"
        ada_groups = []
        if rest_decay:
            ada_groups.append({"params": [named[n] for n in rest_decay], "lr": lr_adam, "weight_decay": weight_decay})
        if stencil_rule == "adam" and lr_stencil != lr_adam:
            st = [n for n in rest_plain if types[n] == "stencil"]
            rest_plain = [n for n in rest_plain if types[n] != "stencil"]
            ada_groups.append({"params": [named[n] for n in st], "lr": lr_stencil, "weight_decay": 0.0})
        ada_groups.append({"params": [named[n] for n in rest_plain], "lr": lr_adam, "weight_decay": 0.0})
        if any(
            self.lr_mult.get(fine_type(n, named[n]), 1.0) != 1.0
            for g in ada_groups
            for n in [k for k, v in named.items() if any(v is q for q in g["params"])]
        ):
            name_of = {id(p): n for n, p in named.items()}
            split = []
            for g in ada_groups:
                by = {}
                for p in g["params"]:
                    by.setdefault(float(self.lr_mult.get(fine_type(name_of[id(p)], p), 1.0)), []).append(p)
                for mult_g, ps in by.items():
                    split.append({"params": ps, "lr": g["lr"] * mult_g, "weight_decay": g["weight_decay"]})
            ada_groups = split
        self.adam = torch.optim.AdamW(
            ada_groups, lr=lr_adam, betas=betas, eps=eps,
            fused=bool(fused and cuda), capturable=cuda,
        )
        self.mat_group = {"params": [named[n] for n in mats], "lr": lr_mix, "weight_decay": wd_mix, "rule": "muon"}
        buckets = {}
        self.soap_mat = self.soap_sten = None
        if matrix_rule == "soap":
            raise NotImplementedError("SOAP matrix_rule requires an external SoapRule module")
        for n in mats:
            p = named[n]
            split = self.glu_split and n.endswith("fc1.weight")
            ubk = None
            if self.unit_balance is not None and n.endswith((".fc1.weight", ".fc2.weight")):
                if n.endswith(".fc2.weight"):
                    ubk = "col"
                else:
                    sib = named.get(n[:-len("fc1.weight")] + "fc2.weight")
                    ubk = "pair" if (sib is not None and p.shape[0] == 2 * sib.shape[1]) else "row"
            met = n if (embed_rule == "metric" and n in embed_names) else None
            buckets.setdefault(
                (tuple(p.shape), split, float(self.lr_mult.get(fine_type(n, p), 1.0)), ubk, met), []
            ).append(p)
        self.buckets = []
        for (shape, split, mult_b, ubk, met), ps in buckets.items():
            out_f, in_f = shape[0], int(torch.tensor(shape[1:]).prod())
            eff_out = out_f // 2 if split else out_f
            self.buckets.append({
                "params": ps,
                "shape": shape,
                "split": split,
                "buf": torch.zeros((len(ps), out_f, in_f), device=dev, dtype=torch.float32),
                "scale": self.rms * max(eff_out, in_f) ** 0.5 * mult_b,
                "fro": min(eff_out, in_f) ** 0.5 * (2 ** 0.5 if split else 1.0),
            })
            b = self.buckets[-1]
            if ubk is not None:
                units = {"pair": out_f // 2, "row": out_f, "col": in_f}[ubk]
                b["ubk"] = ubk
                b["ub_rho2"] = float(min(out_f, in_f)) / units
                b["ubv"] = torch.full((len(ps), units), b["ub_rho2"], device=dev, dtype=torch.float32)
            if met is not None:
                path = embed_metric[met] if isinstance(embed_metric, dict) else embed_metric
                sig = torch.load(path, map_location="cpu", weights_only=False)
                sig = (sig["sigma"] if isinstance(sig, dict) else sig).double()
                assert sig.shape == (in_f, in_f), (sig.shape, in_f)
                ev, evec = torch.linalg.eigh((sig + sig.T) / 2)
                ev = ev.clamp_min(ev.max() * 1e-8).pow(self.embed_pow)
                ev = ev / ev.pow(2).mean().sqrt()
                b["metric"] = ((evec * ev) @ evec.T).to(device=dev, dtype=torch.float32)
            if self.hyper is not None:
                b["radius"] = torch.stack([p.detach().float().norm() for p in ps]).view(-1, 1, 1)
            if self.normuon:
                b["vrow"] = torch.full((len(ps), out_f, 1), 1.0 / max(eff_out, in_f), device=dev, dtype=torch.float32)
            if self.blend is not None:
                b["v"] = torch.zeros((len(ps), out_f, in_f), device=dev, dtype=torch.float32)
            if self.snr is not None or self.wiener is not None:
                b["g2"] = torch.zeros((len(ps), 1, 1), device=dev, dtype=torch.float32)
                b["edge"] = (out_f ** 0.5 + in_f ** 0.5) / (out_f * in_f) ** 0.5
            if self.adamuon is not None:
                b["vo"] = torch.zeros((len(ps), out_f, in_f), device=dev, dtype=torch.float32)
            if self.hyper_match:
                b["hyp"] = b["scale"] * b["fro"] / b["radius"].clamp_min(1e-12)
        if self.blend is not None or self.snr is not None or self.adamuon is not None or self.wiener is not None:
            self._lr_max = torch.zeros((), device=dev, dtype=torch.float32)
            self._t = torch.zeros((), device=dev, dtype=torch.float32)
        if self.mom_sched is not None:
            self._lrm = torch.full((), float(mom_ref), device=dev, dtype=torch.float32)
        self.sten_group = None
        if sten:
            ps = [named[n] for n in sten]
            self.sten_group = {"params": ps, "lr": lr_stencil, "weight_decay": 0.0, "rule": "fourier"}
            self.sten_sizes = [p.shape[0] * p.shape[2] for p in ps]
            self.sten_buf = torch.zeros((9, sum(self.sten_sizes)), device=dev, dtype=torch.float32)
            self.cos, self.sin = _dft9(dev)
        self._link_groups()
        for g in self.param_groups:
            g.setdefault("peak_lr", float(g["lr"]))
        self.defaults = {"capturable": cuda}
        self.info = {
            "n_matrix": sum(named[n].numel() for n in mats),
            "n_matrix_tensors": len(mats),
            "ns_calls_per_step": len(self.buckets),
            "n_stencil_rule": sum(named[n].numel() for n in sten),
            "n_adam": sum(p.numel() for g in self.adam.param_groups for p in g["params"]),
            "matrix_types": list(matrix_types),
            "stencil_rule": stencil_rule,
            "glu_split": self.glu_split,
            "lr_mix": lr_mix,
            "lr_stencil": lr_stencil,
            "lr_adam": lr_adam,
            "wd_mix": wd_mix,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "rms": rms,
            "betas": list(betas),
            "unit_balance": self.unit_balance,
            "ub_beta": self.ub_beta,
            "embed_rule": self.embed_rule,
            "n_unit_balanced": sum(p.numel() for b in self.buckets if "ubk" in b for p in b["params"]),
        }

    def _link_groups(self):
        self.param_groups = [self.mat_group] + ([self.sten_group] if self.sten_group else []) + self.adam.param_groups

    def zero_grad(self, set_to_none=True):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()

    def state_dict(self):
        own = [
            {k: (float(v) if torch.is_tensor(v) else v) for k, v in g.items() if k != "params"}
            for g in [self.mat_group] + ([self.sten_group] if self.sten_group else [])
        ]
        extra = {
            "buckets": [
                {k: b[k] for k in ("radius", "vrow", "v", "g2", "vo", "hyp", "ubv") if torch.is_tensor(b.get(k))}
                for b in self.buckets
            ]
        }
        for k in ("_t", "_lr_max", "_lrm"):
            if hasattr(self, k):
                extra[k] = getattr(self, k)
        return {
            "adam": self.adam.state_dict(),
            "bufs": [b["buf"] for b in self.buckets],
            "sten_buf": self.sten_buf if (self.sten_group and self.soap_sten is None) else None,
            "own_groups": own,
            "extra": extra,
        }

    def load_state_dict(self, sd):
        self.adam.load_state_dict(sd["adam"])
        for b, t in zip(self.buckets, sd["bufs"]):
            b["buf"].copy_(t)
        if self.sten_group and self.soap_sten is None and sd.get("sten_buf") is not None:
            self.sten_buf.copy_(sd["sten_buf"])
        for g, saved in zip([self.mat_group] + ([self.sten_group] if self.sten_group else []), sd.get("own_groups", [])):
            g.update(saved)
        extra = sd.get("extra", {})
        for b, saved in zip(self.buckets, extra.get("buckets", [])):
            for k, t in saved.items():
                if k in b:
                    b[k].copy_(t)
        for k in ("_t", "_lr_max", "_lrm"):
            if hasattr(self, k) and k in extra:
                getattr(self, k).copy_(extra[k])
        self._link_groups()
        for g in self.param_groups:
            g.setdefault("peak_lr", float(g["lr"]))

    @torch.no_grad()
    def step(self):
        mu = self.momentum
        g = self.mat_group
        lr, wd = g["lr"], g["weight_decay"]
        if self.mom_sched is not None:
            lr_t = torch.as_tensor(lr, dtype=torch.float32, device=self._lrm.device)
            self._lrm.copy_(torch.maximum(self._lrm, lr_t))
            ratio = (lr_t / self._lrm.clamp_min(1e-12)).clamp(1e-6, 1.0)
            mu = (1.0 - (1.0 - self.momentum) * ratio.pow(self.mom_sched)).clamp(max=self.mom_max)
        decay = 1.0 - lr * wd
        self._extra = (
            self.hyper is not None or self.cwd or self.normuon or self.wd_couple
            or self.blend is not None or self.snr is not None or self.adamuon is not None
            or self.wiener is not None
        )
        wd_eff = wd * (lr / g["peak_lr"]) if self.wd_couple else wd
        if self.blend is not None or self.snr is not None or self.adamuon is not None or self.wiener is not None:
            self._t += 1.0
            corr2 = 1.0 - 0.98 ** self._t
            corr3 = 1.0 - 0.999 ** self._t
            self._lr_max.copy_(
                torch.maximum(self._lr_max, torch.as_tensor(lr, dtype=torch.float32, device=self._lr_max.device))
            )
            alpha = (1.0 - lr / self._lr_max.clamp_min(1e-12)).clamp(0.0, 1.0) ** (self.blend or 1.0)
        plain_ps, plain_os = [], []
        for b in self.buckets:
            ps = b["params"]
            if ps[0].grad is None:
                continue
            G = torch.stack([p.grad.reshape(b["buf"].shape[1:]) for p in ps])
            buf = b["buf"]
            if self._extra and (self.blend is not None or self.snr is not None or self.wiener is not None):
                G0 = G.clone()
            buf.lerp_(G, 1.0 - mu)
            U = G.lerp_(buf, mu) if self.nesterov else buf
            K, out_f, in_f = U.shape
            if b["split"]:
                U = U.reshape(K * 2, out_f // 2, in_f)
            if "metric" in b:
                U = U @ b["metric"]
            if self.wiener is not None:
                g2 = b["g2"]
                g2.lerp_(G0.pow(2).sum(dim=(-2, -1), keepdim=True), 0.02)
                e_g = g2 / corr2
                r0 = (1.0 - mu) / (1.0 + mu)
                noise = ((e_g - buf.pow(2).sum(dim=(-2, -1), keepdim=True)) / (1.0 - r0)).clamp_min(0.05 * e_g)
                c_u = (1.0 - mu) ** 2 + mu * mu * r0 + 2.0 * mu * (1.0 - mu) ** 2 if self.nesterov else r0
                tau = self.wiener * (c_u * noise).sqrt() * b["edge"]
                O = wiener_polar(U, tau, self.ns_steps, dtype=self.ns_dtype).reshape(K, out_f, in_f)
            else:
                O = newton_schulz(U, self.ns_steps, dtype=self.ns_dtype).reshape(K, out_f, in_f)
            if "metric" in b:
                O = O.to(torch.float32) @ b["metric"]
                O = O * (b["fro"] / O.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12))
            if "ubk" in b:
                O = O.to(torch.float32)
                kind, v, rho2 = b["ubk"], b["ubv"], b["ub_rho2"]
                if kind == "col":
                    n2 = O.pow(2).sum(dim=-2)
                else:
                    n2 = O.pow(2).sum(dim=-1)
                    if kind == "pair":
                        n2 = n2[:, :out_f // 2] + n2[:, out_f // 2:]
                v.lerp_(n2, 1.0 - self.ub_beta)
                sc = (rho2 / v.clamp_min(rho2 / self.ub_max ** 2)).pow(0.5 * self.unit_balance)
                if kind == "col":
                    O = O * sc.unsqueeze(-2)
                elif kind == "pair":
                    O = O * torch.cat([sc, sc], dim=1).unsqueeze(-1)
                else:
                    O = O * sc.unsqueeze(-1)
                O = O * (b["fro"] / O.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12))
            if not self._extra:
                O = O.to(torch.float32) * (lr * (-b["scale"]))
                plain_ps.extend(ps)
                plain_os.extend(O.view(len(ps), *b["shape"]).unbind(0))
                continue
            O = O.to(torch.float32)
            if self.normuon:
                v = b["vrow"]
                v.lerp_(O.pow(2).mean(-1, keepdim=True), 0.05)
                O = O / (v.sqrt() + 1e-8)
                O = O * (b["fro"] / O.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12))
            if self.adamuon is not None:
                vo = b["vo"]
                vo.lerp_(O * O, 1.0 - self.adamuon)
                O = O / ((vo / (1.0 - self.adamuon ** self._t)).sqrt() + 1e-8)
                O = O * (b["fro"] / O.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12))
            mult = 1.0
            if self.snr is not None:
                g2 = b["g2"]
                if self.wiener is None:
                    g2.lerp_(G0.pow(2).sum(dim=(-2, -1), keepdim=True), 0.02)
                r0 = (1.0 - mu) / (1.0 + mu)
                q = ((buf.pow(2).sum(dim=(-2, -1), keepdim=True) / (g2 / corr2).clamp_min(1e-30) - r0) / (1.0 - r0)).clamp(1e-4, 1.0)
                mult = q.pow(self.snr)
            if self.blend is not None:
                vv = b["v"]
                vv.lerp_(G0 * G0, 0.001)
                adam = buf / ((vv / corr3).sqrt() + 1e-8)
                step = (O * (b["scale"] * (1.0 - alpha)) + adam * alpha) * mult
            else:
                step = O * (b["scale"] * mult) if self.hyper is None else O
            if self.hyper is not None:
                R = b["radius"]
                step = step * (R * b.get("hyp", self.hyper) / step.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)) * mult
                for k, p in enumerate(ps):
                    p.sub_(step[k].view(p.shape) * lr)
                    p.mul_(R[k].view(()) / p.norm().clamp_min(1e-12))
                continue
            for k, p in enumerate(ps):
                st = step[k].view(p.shape)
                if self.cwd:
                    p.sub_(torch.where(st * p >= 0, p, torch.zeros_like(p)) * (lr * wd_eff))
                    p.sub_(st * lr)
                else:
                    p.mul_(1.0 - lr * wd_eff).sub_(st * lr)
        if plain_ps:
            torch._foreach_mul_(plain_ps, decay)
            torch._foreach_add_(plain_ps, plain_os)
        if self.sten_group is not None and self.sten_group["params"][0].grad is not None:
            ps = self.sten_group["params"]
            G = torch.cat([p.grad.permute(1, 0, 2).reshape(9, -1) for p in ps], dim=1)
            self.sten_buf.lerp_(G, 1.0 - mu)
            U = G.lerp_(self.sten_buf, mu) if self.nesterov else self.sten_buf
            O = fourier_phase(U, self.cos, self.sin) * (self.sten_group["lr"] * (-3.0 * self.rms))
            o = 0
            sten_upd = []
            for p, n in zip(ps, self.sten_sizes):
                S, _, C = p.shape
                sten_upd.append(O[:, o:o + n].reshape(9, S, C).permute(1, 0, 2).contiguous())
                o += n
            torch._foreach_add_(ps, sten_upd)
        self.adam.step()

    def maintain(self):
        return


def build_optimizer(model, spec, lr, wd, cuda=True):
    spec = dict(spec or {})
    name = spec.get("name", "adamw")
    kw = dict(spec.get("kw", {}))
    info = {"name": name, "lr": lr, "wd": wd, "kw": kw}
    if name == "adamw":
        betas = tuple(spec.get("betas", (0.9, 0.999)))
        opt = torch.optim.AdamW(baseline_groups(model, wd), lr=lr, betas=betas, fused=cuda, **kw)
        info.update(capturable=True, betas=betas)
        return opt, info
    if name == "jenith":
        opt = JenithOpt(model, lr=lr, weight_decay=wd, **kw)
        info.update(capturable=bool(cuda), **opt.info)
        return opt, info
    raise ValueError(f"unknown optimizer {name!r}")

"""Optional CUDA-graph replay for the fused path (static shapes only).

At small batch the fused model is limited by the host, not the GPU: one
training step is ~390 kernel launches plus a few hundred tiny torch calls, all
issued from Python. A CUDA graph records those launches once and replays them
with a single driver call, which removes the Python / launch overhead
completely. The Triton kernels are captured like any other launch because
they are issued on the current stream (see triton_ops.K).

    from jenith_vision.kernels import patch_jenith
    from jenith_vision.kernels.graph import GraphedInference, GraphedTrainStep

    patch_jenith(model)
    infer = GraphedInference(model.eval(), example_batch)      # fixed batch shape
    logits = infer(x)                                          # replay

    step = GraphedTrainStep(model.train(), optimizer, criterion, example_x, example_y)
    loss = step(x, y)                                          # fwd + bwd + optimizer.step()

Constraints (the usual CUDA-graph rules, nothing specific to these kernels)
  * input shapes are fixed at capture time; a different shape needs a new graph;
  * everything captured is replayed verbatim: optimizer hyper-parameters that are
    Python floats (learning rate, weight decay) are frozen into the graph. Use
    this for constant-LR phases / benchmarking, or pass `lr` as a CUDA tensor and
    update it in place; gradient clipping, EMA updates etc. must be inside
    `extra` (captured) or done outside between replays;
  * no host synchronisation inside the captured region (`.item()`, prints);
  * capturing only records the kernels, it does not run them: the captured
    step / forward first executes on the first replay.
The reference model can be captured the same way (works for any nn.Module), so
this is a property of the training loop, not of the fused kernels; it is kept
separate from `patch_jenith` for that reason.
"""

import torch
from . import h100 as _H


def _warm(fn, n):
    for _ in range(n):
        fn()
    torch.cuda.synchronize()


class GraphedInference:
    """Capture `model(x)` (no grad, autocast) for a fixed input shape."""

    def __init__(self, model, example, amp_dtype=torch.bfloat16, warmup=3, clone_output=True):
        self.amp_dtype = amp_dtype
        self.clone_output = clone_output
        self.static_in = example.detach().clone()
        self.model = model

        def run():
            with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                return model(self.static_in)

        _warm(run, warmup)                      # compile kernels, settle the allocator
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_out = run()

    def __call__(self, x):
        self.static_in.copy_(x)
        self.graph.replay()
        return self.static_out.clone() if self.clone_output else self.static_out


class GraphedTrainStep:
    """Capture forward + loss + backward + optimizer.step() for fixed shapes.

    `optimizer` must be created with `capturable=True` (PyTorch refuses to
    capture step() otherwise), e.g. AdamW(..., fused=True, capturable=True). `extra` (optional) is called after backward and before
    optimizer.step() inside the captured region, e.g. for gradient clipping.
    """

    def __init__(self, model, optimizer, criterion, example_x, example_y,
                 amp_dtype=torch.bfloat16, warmup=3, extra=None):
        self.static_x = example_x.detach().clone()
        self.static_y = example_y.detach().clone()

        def step():
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = criterion(model(self.static_x), self.static_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if extra is not None:
                extra()
            optimizer.step()
            return loss

        _warm(step, warmup)                     # also creates the optimizer state
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_loss = step()

    def __call__(self, x, y):
        self.static_x.copy_(x)
        self.static_y.copy_(y)
        self.graph.replay()
        return self.static_loss


# ============================================================================
# Round 2: graphs without hand-management
# ============================================================================

from collections import OrderedDict  # noqa: E402


def _detach(out):
    if isinstance(out, (tuple, list)):
        return tuple(o.detach() if torch.is_tensor(o) else o for o in out)
    return out.detach() if torch.is_tensor(out) else out


def capture(fn, pool=None, stream=None):
    """Capture `fn()` into a CUDA graph; returns (graph, fn's detached result).

    `pool` (a `torch.cuda.graph_pool_handle()`) lets several graphs that are never replayed
    concurrently allocate from one private pool instead of one pool each. Pass the same
    `stream` (a `torch.cuda.Stream`) for all of them: the allocator only hands a free block
    to the stream it was first allocated on, so a new capture stream per graph would leave
    the shared pool unused.

    Same steps as `torch.cuda.graph`, plus cleanup when the capture fails. With
    the stock context manager a failed capture leaves the capture stream
    current and the default CUDA generator in capture mode (every later
    `torch.rand` then raises), because `capture_end()` throws before either is
    restored. Here both are put back before the error is re-raised, so the
    caller can keep running eagerly."""
    import gc
    torch.cuda.synchronize()
    gc.collect()                               # dead autograd graphs keep AccumulateGrad nodes of the default stream
    torch.cuda.empty_cache()                   # the graph allocates from its own pool
    dev = torch.cuda.current_device()
    gen = torch.cuda.default_generators[dev]
    saved = gen.clone_state() if hasattr(gen, "clone_state") else None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(torch.cuda.Stream() if stream is None else stream):
        # "thread_local": only the capturing thread is restricted. With the default ("global") a
        # CUDA call from ANY thread invalidates the capture, and a DataLoader's pin-memory thread
        # (cudaHostAlloc) does exactly that while the training thread captures.
        kw = {"capture_error_mode": "thread_local"}
        if pool is not None:
            kw["pool"] = pool
        try:
            graph.capture_begin(**kw)
        except TypeError:                       # older PyTorch without capture_error_mode
            kw.pop("capture_error_mode")
            graph.capture_begin(**kw)
        try:
            out = _detach(fn())
        except BaseException:
            try:
                graph.capture_end()
            except Exception:
                pass
            if saved is not None:
                try:
                    gen.graphsafe_set_state(saved)
                except Exception:
                    pass
            try:
                torch._C._cuda_endAllocateToPool(dev, graph.pool())
            except Exception:
                pass
            raise
        graph.capture_end()
    return graph, out


def _param_ptrs(model):
    """Addresses of every parameter. A captured graph holds raw pointers: an
    in-place update (optimizer step, load_state_dict) is seen by the next
    replay, a re-allocation (.to(), .half(), assign=True) is not."""
    return tuple(p.data_ptr() for p in model.parameters())


def _zk_sig(model):
    st = model.__dict__.get("_zk")
    if st is None:
        return None
    return (st["enabled"], st["version"], st["backend"], st["fuse_transitions"], st.get("freeze_weights"))


class AutoGraph:
    """Per-input-shape CUDA graphs for eval / no-grad forward calls.

    Installed by `patch_jenith(model, auto_graph=True)`; `model(x)` then just
    works: the first `warmup` calls with a new input signature run eagerly,
    the next one is captured, later ones are replayed. Replay is bit-identical
    to the eager fused forward. Graphs are dropped automatically when a
    parameter is re-allocated or the patch settings change; at most
    `max_graphs` signatures are kept (each graph owns the activations of one
    forward pass)."""

    def __init__(self, warmup=2, max_graphs=4, clone_output=True):
        self.warmup = max(1, int(warmup))
        self.max_graphs = int(max_graphs)
        self.clone_output = clone_output
        self.entries = OrderedDict()
        self.last = None
        self.stats = {"captures": 0, "replays": 0, "eager": 0, "failed": 0}

    def clear(self):
        self.entries.clear()
        self.last = None

    def note_fallback(self):
        """Called by patch._forward when the eager call that followed a `None`
        from this object fell back to the reference forward: that input
        signature is never captured (the reference path is not capturable)."""
        e = self.last
        if e is not None and not e["dead"]:
            e["dead"] = True
            e["g"] = None
            self.stats["failed"] += 1

    def __deepcopy__(self, memo):               # EMA copies start without graphs
        return AutoGraph(self.warmup, self.max_graphs, self.clone_output)

    def __call__(self, model, x):
        amp = torch.is_autocast_enabled("cuda")
        key = (tuple(x.shape), x.dtype, x.device, torch.get_autocast_dtype("cuda") if amp else None)
        e = self.entries.get(key)
        if e is None:
            e = self.entries[key] = {"calls": 0, "g": None, "dead": False}
            while len(self.entries) > self.max_graphs:
                self.entries.popitem(last=False)
        else:
            self.entries.move_to_end(key)
        self.last = e
        if e["dead"]:
            self.stats["eager"] += 1
            return None
        g = e["g"]
        if g is not None and (g["ptrs"] != _param_ptrs(model) or g["sig"] != _zk_sig(model)):
            g = e["g"] = None
            e["calls"] = self.warmup            # kernels are warm: recapture right away
        if g is None:
            e["calls"] += 1
            if e["calls"] <= self.warmup:
                self.stats["eager"] += 1
                return None
            try:
                g = e["g"] = self._capture(model, x)
            except Exception:                   # e.g. this shape falls back to the reference forward
                e["dead"] = True
                self.stats["failed"] += 1
                return None
        st = model.__dict__["_zk"]
        if st.get("freeze_weights"):
            st["wcache"].refresh()
        g["in"].copy_(x)
        g["graph"].replay()
        self.stats["replays"] += 1
        return g["out"].clone() if self.clone_output else g["out"]

    def _capture(self, model, x):
        static_in = x.detach().clone()
        fb = model.__dict__["_zk"]["fallbacks"]
        # capturing -> patch._forward takes the eager fused path
        graph, static_out = capture(lambda: model(static_in))
        if model.__dict__["_zk"]["fallbacks"] != fb:
            raise RuntimeError("fused path fell back to the reference forward")
        self.stats["captures"] += 1
        return {"graph": graph, "in": static_in, "out": static_out,
                "ptrs": _param_ptrs(model), "sig": _zk_sig(model)}


class TrainStep:
    """A whole optimizer step as one CUDA-graph replay, with nothing to manage.

        step = TrainStep(model, optimizer, criterion, clip_grad=1.0, post_step=ema.update)
        for x, y in loader:
            loss = step(x, y)          # 0-dim CUDA tensor, valid until the next call
            scheduler.step()           # learning-rate changes are picked up

    The captured region is: autocast forward -> loss -> zero_grad -> backward ->
    [clip_grad_norm_] -> optimizer.step() -> [post_step()]. One step is ~1,000
    kernel launches issued from Python when run eagerly; replay issues them
    with a single driver call, so the step time no longer depends on the host
    CPU.

    * `loss_fn(model, *batch)` may replace `criterion(model(x), y)`; it returns
      the loss or a tuple `(loss, *tensors)` (e.g. the logits for accuracy
      bookkeeping). Python numbers in `batch` (a mixup lambda) are turned into
      0-dim CUDA tensors.
    * Works per batch signature (shapes + dtypes). The first `warmup` steps of
      a signature run eagerly (they are real steps), then one capture, then
      replays. Signatures seen fewer times (a short last batch) just run
      eagerly; results are identical either way.
    * The learning rate of every param group is moved into a float32 CUDA
      tensor (PyTorch's tensor-LR path of the fused optimizers), so schedulers
      and `group["lr"] = value` assignments keep working; `graph=False` runs
      the very same step eagerly, with the same LR representation. Other
      optimizer hyper-parameters are baked into the graph; changing them (or
      re-allocating parameters) triggers a re-capture.
    * `accum_steps=k`: every call is one micro-batch (loss / k is
      back-propagated into the existing .grad tensors); every k-th call also
      clips, steps and zeroes the gradients.
    * The optimizer must be capturable: torch.optim AdamW / Adam / SGD ... with
      `fused=True` (set `capturable=True` at construction, or let TrainStep set
      the flag before the first step).
    * No host synchronisation inside loss_fn / post_step (`.item()`, prints).
    * `share_pool=True` (default): all graphs of this TrainStep (the two graphs of an
      accumulation cycle, one pair per input resolution) allocate from ONE private memory
      pool, so graph memory is the maximum over the graphs instead of their sum (the
      128x4 recipe at 224 px needs 2 x 5.8 GB without it, more than a 12 GB card has).
      Consequence: a returned tensor is valid only until the next call (use it, or add it
      to a GPU accumulator, before stepping again).
    * Returned tensors are detached. Do not keep other tensors that still carry
      this model's autograd history (e.g. a logits tensor from a manual forward)
      alive across steps: their graph pins autograd nodes of the default stream,
      which a capture cannot use. If a capture fails, TrainStep warns once and
      keeps training eagerly (`stats["capture_error"]`).
    """

    def __init__(self, model, optimizer, criterion=None, loss_fn=None, clip_grad=None,
                 post_step=None, amp_dtype=torch.bfloat16, warmup=2, accum_steps=1, graph=True,
                 share_pool=True):
        if (criterion is None) == (loss_fn is None):
            raise ValueError("pass exactly one of criterion / loss_fn")
        self.model = model
        self.raw = getattr(model, "_orig_mod", model)
        self.optimizer = optimizer
        self.loss_fn = loss_fn or (lambda m, x, y: criterion(m(x), y))
        self.clip_grad = clip_grad
        self.post_step = post_step
        self.amp_dtype = amp_dtype
        self.warmup = max(1, int(warmup))
        self.accum = max(1, int(accum_steps))
        self.use_graph = bool(graph) and torch.cuda.is_available()
        self.params = [p for p in self.raw.parameters() if p.requires_grad]
        self.device = self.params[0].device
        self.entries = {}
        self.micro = 0                          # micro-batch index inside an accumulation cycle
        self.stats = {"captures": 0, "replays": 0, "eager": 0}
        self.share_pool = bool(share_pool)
        self._pool = None
        self._stream = None
        self._lr = []
        self.cuda = self.device.type == "cuda"
        if self.use_graph:
            for g in self.optimizer.param_groups:
                if "capturable" in g:
                    g["capturable"] = True
            self.optimizer.defaults["capturable"] = True
        if self.cuda:
            self._sync_lr()                     # same LR representation with and without graphs

    # -- optimizer plumbing -------------------------------------------------
    def _sync_lr(self):
        """Keep each group's LR in one persistent float32 CUDA tensor."""
        groups = self.optimizer.param_groups
        if len(self._lr) != len(groups):
            self._lr = [None] * len(groups)
        for i, g in enumerate(groups):
            cur = g["lr"]
            t = self._lr[i]
            if cur is t:
                continue
            val = float(cur)
            if t is None:
                t = self._lr[i] = torch.tensor(val, dtype=torch.float32, device=self.device)
            else:
                t.fill_(val)
            g["lr"] = t

    def _hyper(self):
        skip = ("params", "lr", "initial_lr")
        return tuple(tuple((k, v) for k, v in sorted(g.items(), key=lambda kv: kv[0])
                           if k not in skip and not torch.is_tensor(v))
                     for g in self.optimizer.param_groups)

    # -- the step itself (shared by the eager path and the capture) ----------
    def _run(self, inputs, do_step):
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            out = self.loss_fn(self.model, *inputs)
        loss = out[0] if isinstance(out, (tuple, list)) else out
        if self.accum == 1:
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
        elif _H.flag("grad_foreach") and all(p.grad is not None for p in self.params):
            # h100: the same accumulation, p.grad += g, as a few multi-tensor launches instead of one tiny add per
            # parameter tensor (485 AccumulateGrad launches per micro-batch in the census of the Jenith Vision step)
            grads = torch.autograd.grad(loss / self.accum, self.params, allow_unused=True)
            acc = [p.grad for p, g in zip(self.params, grads) if g is not None]
            torch._foreach_add_(acc, [g for g in grads if g is not None])
        else:
            (loss / self.accum).backward()
        if do_step:
            if self.clip_grad:
                torch.nn.utils.clip_grad_norm_(self.params, self.clip_grad)
            self.optimizer.step()
            if self.accum > 1:
                if _H.flag("grad_foreach"):
                    gs = [p.grad for g in self.optimizer.param_groups for p in g["params"] if p.grad is not None]
                    by = {}
                    for t in gs:                                  # one multi-tensor fill per dtype
                        by.setdefault((t.dtype, t.device), []).append(t)
                    for ts in by.values():
                        torch._foreach_zero_(ts)
                else:
                    self.optimizer.zero_grad(set_to_none=False)
            if self.post_step is not None:
                self.post_step()
        # detached: a caller that keeps the loss / logits must not keep this step's autograd
        # graph (and its per-parameter AccumulateGrad nodes) alive into the next capture
        return _detach(out)

    def _inputs(self, batch):
        return [v if torch.is_tensor(v) else torch.tensor(float(v), dtype=torch.float32, device=self.device)
                for v in batch]

    def _statics(self, batch):
        out = []
        for v in batch:
            if torch.is_tensor(v):
                out.append(v.detach().to(self.device, copy=True))
            else:
                out.append(torch.tensor(float(v), dtype=torch.float32, device=self.device))
        return out

    def _capture(self, batch, do_step):
        statics = self._statics(batch)
        if self.share_pool and self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
            self._stream = torch.cuda.Stream()
        graph, out = capture(lambda: self._run(statics, do_step), pool=self._pool, stream=self._stream)
        self.stats["captures"] += 1
        return {"graph": graph, "in": statics, "out": out}

    def __call__(self, *batch):
        do_step = (self.micro + 1) % self.accum == 0
        self.micro = (self.micro + 1) % self.accum
        if self.cuda:
            self._sync_lr()
        if not self.use_graph or not self.raw.training:
            self.stats["eager"] += 1
            return self._run(self._inputs(batch), do_step)
        key = tuple((tuple(v.shape), v.dtype) if torch.is_tensor(v) else ("scalar",) for v in batch)
        e = self.entries.get(key)
        if e is None:
            if len(self.entries) >= 4:
                self.entries.clear()
            e = self.entries[key] = {"calls": 0, "graphs": {}, "sig": None}
        sig = (_param_ptrs(self.raw), _zk_sig(self.raw), self._hyper())
        if e["graphs"] and e["sig"] != sig:
            e["graphs"] = {}
        g = e["graphs"].get(do_step)
        if g is None:
            e["calls"] += 1
            # accumulation needs existing .grad tensors (static addresses) before a capture
            ready = e["calls"] > self.warmup * self.accum and (
                self.accum == 1 or all(p.grad is not None for p in self.params))
            if not ready:
                self.stats["eager"] += 1
                return self._run(self._inputs(batch), do_step)
            try:
                g = e["graphs"][do_step] = self._capture(batch, do_step)
            except Exception as err:            # stay correct: keep stepping eagerly
                import warnings
                warnings.warn(f"jenith_vision.kernels.TrainStep: CUDA-graph capture failed ({err!r}); "
                              "continuing without graphs")
                self.use_graph = False
                self.stats["capture_error"] = repr(err)[:300]
                self.stats["eager"] += 1
                return self._run(self._inputs(batch), do_step)
            e["sig"] = (_param_ptrs(self.raw), _zk_sig(self.raw), self._hyper())
        for s, v in zip(g["in"], batch):
            if torch.is_tensor(v):
                s.copy_(v)
            else:
                s.fill_(float(v))
        g["graph"].replay()
        self.stats["replays"] += 1
        if do_step:
            # optimizer work that cannot be captured (e.g. the QR refresh of a SOAP eigenbasis)
            maintain = getattr(self.optimizer, "maintain", None)
            if maintain is not None:
                maintain()
        return g["out"]

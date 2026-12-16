"""Dual-architecture (Hopper sm_90a & Blackwell sm_100a) CUDA/CUTLASS extension loader."""
import hashlib
import os

import torch

_CACHE = {}
_ERRORS = {}


def cap():
    if not torch.cuda.is_available():
        return (0, 0)
    return torch.cuda.get_device_capability(0)


def is_hopper():
    return cap() == (9, 0)


def is_blackwell():
    return cap()[0] == 10


def is_hopper_or_newer():
    return cap()[0] >= 9


def num_sms():
    if not torch.cuda.is_available():
        return 132
    return int(torch.cuda.get_device_properties(0).multi_processor_count)


def arch_flags():
    maj, mn = cap()
    if (maj, mn) == (9, 0):
        return "9.0a", "sm90a", ["-gencode=arch=compute_90a,code=sm_90a"]
    if maj == 10 and mn in (0, 1, 3):
        return f"{maj}.{mn}a", f"sm{maj}{mn}a", [f"-gencode=arch=compute_{maj}{mn}a,code=sm_{maj}{mn}a"]
    return f"{maj}.{mn}", f"sm{maj}{mn}", [f"-gencode=arch=compute_{maj}{mn},code=sm_{maj}{mn}"]


def load_cuda(base_name, rel_src, extra_ldflags=None, extra_cflags=None, use_cutlass=False):
    if base_name in _CACHE:
        return _CACHE[base_name]
    if base_name in _ERRORS or not torch.cuda.is_available():
        return None
    try:
        arch_list, slug, gencode = arch_flags()
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
        from torch.utils.cpp_extension import load
        here = os.path.dirname(os.path.abspath(__file__))
        src = rel_src if os.path.isabs(rel_src) else os.path.join(here, rel_src)
        with open(src, "rb") as fh:
            h8 = hashlib.sha256(fh.read()).hexdigest()[:8]
        mod_name = f"{base_name}_{slug}_{h8}"
        default_cache = os.path.join(
            os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
            "jenith_vision",
            "torch_ext",
            slug,
        )
        root_dir = os.environ.get("TORCH_EXTENSIONS_DIR") or default_cache
        bdir = os.path.join(root_dir, mod_name)
        os.makedirs(bdir, exist_ok=True)
        cuda_flags = ["-O3", "--expt-relaxed-constexpr"] + gencode
        if is_blackwell():
            cuda_flags.append("-DJENITH_ARCH_SM100=1")
        elif is_hopper():
            cuda_flags.append("-DJENITH_ARCH_SM90=1")
        if extra_cflags:
            cuda_flags.extend(extra_cflags)
        inc_paths = []
        if use_cutlass:
            cdir = os.environ.get("CUTLASS_DIR", "/opt/cutlass")
            inc_paths = [os.path.join(cdir, "include"), os.path.join(cdir, "tools", "util", "include")]
            cuda_flags += ["--expt-extended-lambda", "-std=c++20", "-Xcudafe", "--diag_suppress=2908"]
        ext = load(
            name=mod_name,
            sources=[src],
            extra_cuda_cflags=cuda_flags,
            extra_include_paths=inc_paths,
            extra_ldflags=list(extra_ldflags or []),
            build_directory=bdir,
            verbose=False,
        )
        _CACHE[base_name] = ext
        return ext
    except Exception as e:  # noqa: BLE001
        _ERRORS[base_name] = repr(e)[-4000:]
        return None


def error_of(base_name):
    return _ERRORS.get(base_name)

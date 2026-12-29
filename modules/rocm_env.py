"""Revive: AMD ROCm environment setup and hardware decision helpers.

This module must stay importable *before* torch is imported: it only uses the standard
library, and reads torch's version.py as text to detect a ROCm build.
The decision functions take plain values so they can be unit-tested without a GPU.
"""
import os
import sys

AOTRITON_ENV = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"
MIOPEN_FIND_ENV = "MIOPEN_FIND_MODE"
OPT_OUT_FLAG = "--no-rocm-experimental-attention"

# 12 GB: cards at or above this keep models in VRAM instead of always offloading to RAM.
OFFLOAD_AUTO_DISABLE_MB = 12 * 1024


def torch_build_info():
    """Return {'hip': ..., 'cuda': ..., 'version': ...} from the installed torch without importing it."""
    info = {"hip": None, "cuda": None, "version": None}
    try:
        import importlib.util
        spec = importlib.util.find_spec("torch")
        if spec is None or not spec.origin:
            return info
        version_py = os.path.join(os.path.dirname(spec.origin), "version.py")
        if not os.path.isfile(version_py):
            return info
        ns = {}
        with open(version_py, "r", encoding="utf-8") as f:
            code = f.read()
        exec(compile(code, version_py, "exec"), ns)  # version.py only assigns constants
        for k in ("hip", "cuda"):
            v = ns.get(k)
            info[k] = str(v) if v else None
        v = ns.get("__version__")
        info["version"] = str(v) if v else None
    except Exception:
        pass
    return info


def is_rocm_build(info=None) -> bool:
    info = info if info is not None else torch_build_info()
    if info.get("hip"):
        return True
    return "rocm" in (info.get("version") or "").lower()


def setup_rocm_env(argv=None, info=None, environ=None, log=print):
    """Set ROCm env vars before torch is imported. Returns a dict describing what was done."""
    argv = sys.argv if argv is None else argv
    environ = os.environ if environ is None else environ
    result = {"rocm_build": False, "aotriton": None, "miopen_find_mode": None}
    if not is_rocm_build(info):
        return result
    result["rocm_build"] = True

    if OPT_OUT_FLAG in argv:
        result["aotriton"] = "disabled by " + OPT_OUT_FLAG
    elif AOTRITON_ENV in environ:
        result["aotriton"] = "left as set by user (%s=%s)" % (AOTRITON_ENV, environ[AOTRITON_ENV])
    else:
        environ[AOTRITON_ENV] = "1"
        result["aotriton"] = "enabled (%s=1)" % AOTRITON_ENV

    if MIOPEN_FIND_ENV in environ:
        result["miopen_find_mode"] = "left as set by user (%s=%s)" % (MIOPEN_FIND_ENV, environ[MIOPEN_FIND_ENV])
    else:
        environ[MIOPEN_FIND_ENV] = "FAST"
        result["miopen_find_mode"] = "FAST (heuristic kernel choice, shorter first-run warm-up)"

    if log is not None:
        log("[ROCm] Detected a ROCm build of PyTorch. Experimental AOTriton attention: %s. MIOpen find mode: %s."
            % (result["aotriton"], result["miopen_find_mode"]))
    return result


def normalize_arch(arch) -> str:
    """'gfx1200:sramecc+:xnack-' -> 'gfx1200'."""
    if not arch:
        return ""
    return str(arch).split(":")[0].strip().lower()


def is_rdna3_or_rdna4(arch) -> bool:
    """RDNA3 = gfx11xx (incl. RDNA3.5 APUs gfx115x), RDNA4 = gfx12xx."""
    a = normalize_arch(arch)
    return a.startswith("gfx11") or a.startswith("gfx12")


def choose_vae_dtype(is_nvidia, is_rocm, arch, bf16_supported, nvidia_major=None,
                     flag_fp16=False, flag_bf16=False, flag_fp32=False, vae_in_cpu=False,
                     is_intel_xpu=False):
    """Pick the VAE dtype name ('fp32', 'fp16', 'bf16'). Keeps the original Fooocus logic and
    adds bf16 for RDNA3/RDNA4 ROCm GPUs. Explicit flags always win."""
    dtype = "fp32"
    if is_nvidia and nvidia_major is not None and bf16_supported and nvidia_major >= 8:
        dtype = "bf16"
    if is_intel_xpu:
        dtype = "bf16"
    if is_rocm and is_rdna3_or_rdna4(arch) and bf16_supported:
        dtype = "bf16"
    if vae_in_cpu:
        dtype = "fp32"
    if flag_fp16:
        dtype = "fp16"
    elif flag_bf16:
        dtype = "bf16"
    elif flag_fp32:
        dtype = "fp32"
    return dtype


def decide_offload(total_vram_mb, is_gpu, disable_flag=False, always_flag=False,
                   threshold_mb=OFFLOAD_AUTO_DISABLE_MB):
    """Return (always_offload: bool, reason: str)."""
    if always_flag:
        return True, "forced by --always-offload-from-vram"
    if disable_flag:
        return False, "disabled by --disable-offload-from-vram"
    if is_gpu and total_vram_mb is not None and total_vram_mb >= threshold_mb:
        return False, ("auto-disabled: GPU has %.1f GB VRAM (>= %d GB), models stay in VRAM between uses. "
                       "Use --always-offload-from-vram to restore offloading."
                       % (total_vram_mb / 1024.0, threshold_mb // 1024))
    return True, "upstream default (always offload to RAM between uses)"


def should_tile_decode(memory_needed_bytes, free_bytes, is_gpu=True, margin=1.1):
    """Use tiled VAE decode up front when the estimated full decode would not fit in free VRAM."""
    if not is_gpu or memory_needed_bytes is None or free_bytes is None:
        return False
    return memory_needed_bytes * margin > free_bytes

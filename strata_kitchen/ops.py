"""FP32 routed-expert reduction with caller-owned output (inference only)."""
from pathlib import Path
import threading

import torch

_lock = threading.Lock()
_loaded_path = None


def extension_available(operator="moe_combine_out"):
    if operator not in ("hc_norm_quant_out", "hc_mix_quant_out", "dense_q8_planes_out", "dense_i8_exact_out", "shared_gu_pair_out", "gdn_finish_quant_out", "strata_f32_out", "strata_row_rms_out", "strata_row_dot_out", "vhead_repack_out", "vhead_argmax_out", "qsa_select_dev_out", "dense_q8_tc_out", "strata_route_out", "strata_bf16_out", "qsa_select_out", "gdn_verify_out", "gdn_commit_dev", "qsa_indexed_out", "hc_norm_out", "hc_mix_out", "hc_combine_out", "moe_combine_out", "gdn_step_out", "packed_gemv_out", "packed_grouped_moe_out", "q81_out", "packed_q81_moe_out", "dense32_out", "gdn_window_out", "gdn_prepare_out", "gdn_finish_out"):
        raise ValueError("Unknown Strata operator")
    return hasattr(torch.ops.strata_kitchen, operator)


def load_extension(path):
    """Explicitly load a trusted, locally built shared library; never build here."""
    global _loaded_path
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError("Expected a shared library file")
    with _lock:
        if _loaded_path == path:
            return
        if any(extension_available(op) for op in ("moe_combine_out", "gdn_step_out", "packed_gemv_out", "packed_grouped_moe_out", "q81_out", "packed_q81_moe_out", "dense32_out", "gdn_window_out", "gdn_prepare_out", "gdn_finish_out")):
            raise RuntimeError("Operator already registered; restart to change extension")
        torch.ops.load_library(str(path))
        if not all(extension_available(op) for op in ("moe_combine_out", "gdn_step_out", "packed_gemv_out", "packed_grouped_moe_out", "q81_out", "packed_q81_moe_out", "dense32_out", "gdn_window_out", "gdn_prepare_out", "gdn_finish_out")):
            raise RuntimeError("Library is missing required operators; rebuild and restart")
        _loaded_path = path


def _overlaps(a, b):
    pa, pb = a.data_ptr(), b.data_ptr()
    return (pb - pa < a.numel() * a.element_size() if pa <= pb
            else pa - pb < b.numel() * b.element_size())


def _validate(parts, weights, shared, out):
    tensors = (parts, weights, out) if shared is None else (parts, weights, shared, out)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError("All inputs and out must be tensors")
    if parts.device.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU and CUDA tensors are supported")
    for t in tensors:
        if (t.layout != torch.strided or t.dtype != torch.float32
                or not t.is_contiguous() or t.is_neg() or t.is_conj()):
            raise ValueError("Expected contiguous, ordinary FP32 tensors")
        if t.device != parts.device or t.requires_grad:
            raise ValueError("All tensors must share a device and not require gradients")
    if parts.ndim != 3:
        raise ValueError("parts must have shape [tokens, experts, hidden]")
    tokens, experts, hidden = parts.shape
    if tokens < 1 or not 1 <= experts <= 15 or hidden < 1:
        raise ValueError("Require positive tokens/hidden and 1..15 experts")
    if weights.shape != (tokens, experts) or out.shape != (tokens, hidden):
        raise ValueError("Incorrect weights or output shape")
    if shared is not None and shared.shape != out.shape:
        raise ValueError("Incorrect shared expert shape")
    if any(_overlaps(out, t) for t in tensors[:-1]):
        raise ValueError("out must not overlap any input")


def moe_combine_out(parts, weights, out, shared=None, *, backend="native"):
    """Write ordered FP32 weighted sum, plus optional pre-scaled shared expert.

    Inputs [T,K,H], [T,K], optional [T,H]; out [T,H] must be disjoint.
    Native is the default; auto uses a loaded CUDA extension if available.
    Strict strata mode errors if unavailable. No retry after a kernel launch.
    The CUDA path requires zero additional workspace and returns out.
    """
    if backend not in ("native", "auto", "strata"):
        raise ValueError("Unknown backend")
    _validate(parts, weights, shared, out)
    available = (backend != "native" and parts.is_cuda and extension_available()
                 and torch.cuda.get_device_capability(parts.device) == (8, 9))
    if backend == "strata" and not available:
        raise RuntimeError("Strata CUDA extension is not available for this input")
    if backend != "native" and available:
        torch.ops.strata_kitchen.moe_combine_out(parts, weights, shared, out)
        return out
    torch.mul(parts[:, 0, :], weights[:, 0, None], out=out)
    for expert in range(1, parts.shape[1]):
        out.addcmul_(parts[:, expert, :], weights[:, expert, None])
    if shared is not None:
        out.add_(shared)
    return out

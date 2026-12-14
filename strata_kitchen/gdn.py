"""One-token FP32 gated delta recurrence in Strata state layout."""
import torch

from .ops import _overlaps, extension_available


def _validate(state, q, k, v, gate, beta, out, pairing, layout):
    if pairing not in ("grouped", "tiled"):
        raise ValueError("pairing must be grouped or tiled")
    if layout not in ("strata", "head_major"):
        raise ValueError("layout must be strata or head_major")
    tensors = (state, q, k, v, gate, beta, out)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError("All arguments must be tensors")
    if state.device.type not in ("cpu", "cuda"):
        raise ValueError("Only CPU and CUDA tensors are supported")
    for t in tensors:
        if (t.layout != torch.strided or t.dtype != torch.float32
                or not t.is_contiguous() or t.is_neg() or t.is_conj()):
            raise ValueError("Expected contiguous ordinary FP32 tensors")
        if t.device != state.device or t.requires_grad:
            raise ValueError("Tensors must share a device and not require gradients")
    if state.ndim != 3 or state.shape[2] != 128:
        raise ValueError("Invalid state geometry")
    if layout == "strata":
        if state.shape[0] != 128:
            raise ValueError("Strata state must be [128, value_heads, 128]")
        hv = state.shape[1]
    else:
        if state.shape[1] != 128:
            raise ValueError("Head-major state must be [value_heads, 128, 128]")
        hv = state.shape[0]
    if q.ndim != 2 or q.shape[1] != 128 or q.shape != k.shape:
        raise ValueError("q and k must be [key_heads, 128]")
    hk = q.shape[0]
    if not 1 <= hk <= hv <= 65535 or hv % hk:
        raise ValueError("Positive divisible head counts <=65535 required")
    if v.shape != (hv, 128) or out.shape != v.shape:
        raise ValueError("v and out must be [value_heads, 128]")
    if gate.shape != (hv,) or beta.shape != gate.shape:
        raise ValueError("gate and beta must be [value_heads]")
    if _overlaps(state, out) or any(
        _overlaps(state, t) or _overlaps(out, t) for t in tensors[1:-1]
    ):
        raise ValueError("state and out must be disjoint from each other and inputs")
    return hk, hv


def gdn_step_out(state, q, k, v, gate, beta, out, *, pairing, layout="strata", backend="native"):
    """Mutate state and write one-token output; return out.

    State [128,Hv,128] (strata) or [Hv,128,128] (head_major).
    q/k [Hk,128] already L2 normalized, q NOT scaled.
    Gate is log decay and beta is already sigmoid-transformed. No batch axis.
    Grouped pairing matches HF Qwen4; tiled pairing matches reordered GGUF.
    CUDA requires no workspace. Native reference uses temporary state tensors.
    On a launched kernel failure abort the request; never retry mutated state.
    """
    if backend not in ("native", "auto", "strata"):
        raise ValueError("Unknown backend")
    hk, hv = _validate(state, q, k, v, gate, beta, out, pairing, layout)
    available = (backend != "native" and state.is_cuda
                 and extension_available("gdn_step_out")
                 and torch.cuda.get_device_capability(state.device) == (8, 9))
    if backend == "strata" and not available:
        raise RuntimeError("Strata GDN CUDA extension is not available for this input")
    if available:
        torch.ops.strata_kitchen.gdn_step_out(state, q, k, v, gate, beta, out, pairing == "grouped", layout == "head_major")
        return out
    heads = torch.arange(hv, device=state.device)
    heads = heads // (hv // hk) if pairing == "grouped" else heads % hk
    kh = k.index_select(0, heads).T.unsqueeze(-1)
    qh = q.index_select(0, heads).T.unsqueeze(-1)
    state_view = state if layout == "strata" else state.transpose(0, 1)
    updated = state_view * gate.exp().view(1, hv, 1)
    delta = (v - (updated * kh).sum(dim=0)) * beta[:, None]
    updated.addcmul_(kh, delta.unsqueeze(0))
    result = (updated * qh).sum(dim=0) * (128 ** -0.5)
    state_view.copy_(updated)
    out.copy_(result)
    return out

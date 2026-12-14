"""Explicit in-process test of native weight casting, admission and reclamation."""
import logging
from pathlib import Path
import sys

import torch

from .lease import leased_moe_combine
from ..ops import load_extension

log = logging.getLogger(__name__)


def _snapshot(patcher, device):
    free, total = torch.cuda.mem_get_info(device)
    return {"native_loaded_bytes": int(patcher.loaded_size()),
            "torch_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "driver_free_bytes": int(free), "driver_total_bytes": int(total)}


def _pending(mm):
    casts = getattr(mm, "PENDING_VBAR_CASTS", None)
    return set(casts) if isinstance(casts, dict) else None


def _check_pending(mm, before):
    after = _pending(mm)
    if before is not None and after is not None and after - before:
        raise RuntimeError("New native VBAR cast leases remained after operation")


@torch.no_grad()
def run_probe(*, backend="strata", cycles=3, tokens=32, require_dynamic=True):
    """Run only from an idle ComfyUI workflow. No model forward is patched.

    The native memory manager may legitimately evict inactive models when
    admitting the synthetic bank. Final cleanup targets only our patcher.
    Synchronizations are diagnostic boundaries, never part of the kernel ABI.
    """
    import comfy.ops as ops
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    import comfy.memory_management as memory

    if backend not in ("native", "strata") or not 1 <= cycles <= 10 or not 1 <= tokens <= 64:
        raise ValueError("Unsupported probe configuration")
    if not all(callable(getattr(mm, n, None)) for n in
               ("load_models_gpu", "loaded_models", "unload_model_and_clones", "get_torch_device")):
        raise RuntimeError("Installed ComfyUI lacks required native memory APIs")
    if not callable(getattr(ops, "CastBiasWeightContext", None)) or not hasattr(mp, "CoreModelPatcher"):
        raise RuntimeError("Installed ComfyUI lacks required native cast/patcher APIs")
    device = torch.device(mm.get_torch_device())
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
        raise RuntimeError("Phase 2 probe requires an SM89 CUDA execution device")
    aimdo_enabled = bool(getattr(memory, "aimdo_enabled", False))
    if require_dynamic and not aimdo_enabled:
        raise RuntimeError("AIMDO is not enabled in the running ComfyUI process")
    if backend == "strata":
        marker = Path(__file__).resolve().parents[2] / ".build" / "extension-path.txt"
        if not marker.is_file():
            raise RuntimeError("Build the extension in the source checkout before running the probe")
        load_extension(marker.read_text(encoding="utf-8").strip())

    experts, hidden = 8, 2048
    rng = torch.Generator(device="cpu").manual_seed(413)
    parts = torch.randn((tokens, experts, hidden), generator=rng, dtype=torch.float32)
    scores = torch.randn((tokens, experts), generator=rng, dtype=torch.float32)
    reference = (parts.double() * scores.double().unsqueeze(-1)).sum(1).float()

    class ProbeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")
            self.bank = ops.manual_cast.Linear(hidden, tokens * experts,
                                               bias=False, device="cpu", dtype=torch.float32)
            self.bank.weight = torch.nn.Parameter(parts.view(-1, hidden), requires_grad=False)
        def get_dtype(self):
            return torch.float32

    model = ProbeModel()
    patcher = mp.CoreModelPatcher(model, device, torch.device("cpu"))
    dynamic = bool(patcher.is_dynamic())
    if require_dynamic and not dynamic:
        raise RuntimeError("Active CoreModelPatcher did not create a dynamic patcher")
    report = {"scope": "synthetic FP32 native cast lease, not a packed expert or real LLM test",
              "backend": backend, "aimdo_enabled": aimdo_enabled, "dynamic_patcher": dynamic,
              "patcher_class": type(patcher).__name__, "allocator": torch.cuda.get_allocator_backend(),
              "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
              "weight_bytes": parts.numel() * parts.element_size(), "cycles": []}
    pending_before = _pending(mm)
    report["pending_cast_tracking_available"] = pending_before is not None
    report["before"] = _snapshot(patcher, device)
    try:
        routing = scores.to(device)
        out = torch.empty((tokens, hidden), dtype=torch.float32, device=device)
        for index in range(cycles):
            mm.throw_exception_if_processing_interrupted()
            mm.load_models_gpu([patcher], memory_required=routing.nbytes + out.nbytes)
            leased_moe_combine(model.bank, routing, out, ops=ops, backend=backend)
            # The context released before synchronization; exercise native
            # current-stream release ordering, not an artificial pre-release wait.
            torch.cuda.synchronize(device)
            _check_pending(mm, pending_before)
            torch.testing.assert_close(out.cpu(), reference, atol=5e-6, rtol=3e-6)
            resident = _snapshot(patcher, device)
            vbar_present = hasattr(model.bank, "_v")
            freed = 0
            if resident["native_loaded_bytes"] > 0:
                freed = patcher.partially_unload(patcher.offload_device, resident["native_loaded_bytes"])
            torch.cuda.synchronize(device)
            after = _snapshot(patcher, device)
            report["cycles"].append({"index": index + 1, "parity": True,
                                     "vbar_present": vbar_present, "after_cast": resident,
                                     "native_reported_freed_bytes": int(freed),
                                     "after_partial_unload": after})
        del routing, out
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            # Only our synthetic model; never unload_all_models or reset global caches.
            if any(p is patcher for p in mm.loaded_models()):
                mm.unload_model_and_clones(patcher)
            if not failed:
                torch.cuda.synchronize(device)
                _check_pending(mm, pending_before)
                if any(p is patcher for p in mm.loaded_models()):
                    raise RuntimeError("Native unload left the synthetic patcher registered")
                report["after_unload"] = _snapshot(patcher, device)
        except Exception:
            if not failed:
                raise
            log.exception("Native probe cleanup failed after the original error")
    # A numerical pass alone is not evidence of paging/eviction.
    reclaimed = all(c["native_reported_freed_bytes"] > 0 and
                    c["after_partial_unload"]["native_loaded_bytes"] <
                    c["after_cast"]["native_loaded_bytes"] for c in report["cycles"])
    paged = all(c["vbar_present"] for c in report["cycles"])
    report["status"] = ("passed" if dynamic and paged and reclaimed and pending_before is not None
                        and report["after_unload"]["native_loaded_bytes"] == 0 else "inconclusive")
    report["observed_partial_reclamation"] = reclaimed
    report["observed_vbar_path"] = paged
    return report

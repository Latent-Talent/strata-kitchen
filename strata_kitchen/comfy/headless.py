"""Native integration diagnostics for isolated workers or explicit idle workflow node."""
from pathlib import Path

import torch

from .lease import leased_moe_combine
from .probe import run_probe, _pending, _check_pending, _snapshot
from ..ops import load_extension
from ..gdn import gdn_step_out


def _native():
    import comfy.ops as ops
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    return ops, mm, mp, torch.device(mm.get_torch_device())


def _load():
    marker = Path(__file__).resolve().parents[2] / ".build" / "extension-path.txt"
    load_extension(marker.read_text(encoding="utf-8").strip())


def _unload(mm, patcher, device):
    torch.cuda.synchronize(device)
    if any(p is patcher for p in mm.loaded_models()):
        mm.unload_model_and_clones(patcher)
    torch.cuda.synchronize(device)
    if any(p is patcher for p in mm.loaded_models()):
        raise RuntimeError("Native manager left test patcher registered")


def weights(cycles):
    # Two geometries and both providers. Each invokes the same probe used
    # by the future custom node, including admission, eviction and reacquire.
    results = [run_probe(backend=mode, cycles=cycles, tokens=t, require_dynamic=True)
               for mode, t in (("native", 32), ("strata", 32), ("strata", 64))]
    return {"status": "passed" if all(r["status"] == "passed" for r in results)
            else "inconclusive", "probes": results}


def _bank(ops, mp, device, parts):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")
            self.bank = ops.manual_cast.Linear(parts.shape[-1], parts.shape[0] * parts.shape[1],
                                               bias=False, device="cpu", dtype=torch.float32)
            self.bank.weight = torch.nn.Parameter(parts.view(-1, parts.shape[-1]), requires_grad=False)
        def get_dtype(self):
            return torch.float32
    return mp.CoreModelPatcher(Model(), device, torch.device("cpu"))


@torch.no_grad()
def leases(cycles):
    ops, mm, mp, device = _native()
    _load()
    g = torch.Generator().manual_seed(523)
    a = torch.randn((32, 8, 2048), generator=g)
    b = torch.randn(a.shape, generator=g)
    scores = torch.randn((32, 8), generator=g)
    refs = [(p.double() * scores.double()[..., None]).sum(1).float() for p in (a, b)]
    pa, pb = (_bank(ops, mp, device, p) for p in (a, b))
    clone = pa.clone()
    routing = scores.to(device)
    out = torch.empty_like(refs[0], device=device)
    pending = _pending(mm)
    records = []
    class InjectedFailure(Exception):
        pass

    def compute(patcher, reference):
        mm.load_models_gpu([patcher], memory_required=routing.nbytes + out.nbytes)
        leased_moe_combine(patcher.model.bank, routing, out, ops=ops, backend="strata")
        torch.cuda.synchronize(device)
        _check_pending(mm, pending)
        torch.testing.assert_close(out.cpu(), reference, atol=5e-6, rtol=3e-6)
        if not hasattr(patcher.model.bank, "_v"):
            raise RuntimeError("Synthetic bank did not enter native VBAR path")
        return _snapshot(patcher, device)

    try:
        compute(pa, refs[0])
        from ..ops import moe_combine_out
        for launch_first in (False, True):
            def fail(parts, weights, output, *, backend):
                if launch_first:
                    moe_combine_out(parts, weights, output, backend=backend)
                raise InjectedFailure("intentional exception inside cast lease")
            try:
                leased_moe_combine(pa.model.bank, routing, out, ops=ops,
                                   backend="strata", reducer=fail)
            except InjectedFailure:
                pass
            else:
                raise RuntimeError("Injected exception did not propagate")
            torch.cuda.synchronize(device)
            _check_pending(mm, pending)
            compute(pa, refs[0])
            records.append({"case": "exception_after_launch" if launch_first else "exception_before_launch",
                            "parity_after_recovery": True})
        for i in range(cycles):
            mm.throw_exception_if_processing_interrupted()
            records.append({"case": "model_and_clone_switch", "cycle": i + 1,
                            "clone": compute(clone, refs[0]),
                            "other": compute(pb, refs[1]),
                            "original": compute(pa, refs[0])})
        # Explicitly unload/re-admit the other model, without allocating
        # artificial VRAM pressure or touching a real user model.
        _unload(mm, pb, device)
        records.append({"case": "second_model_reload", "snapshot": compute(pb, refs[1])})
    finally:
        for p in (clone, pa, pb):
            _unload(mm, p, device)
    _check_pending(mm, pending)
    return {"status": "passed" if pending is not None else "inconclusive",
            "pending_cast_tracking_available": pending is not None, "cases": records,
            "scope": "synthetic clone and model switches, not concurrent or forced-pressure execution"}


@torch.no_grad()
def state(cycles):
    ops, mm, _, device = _native()
    from comfy.model_state import ModelState
    from comfy.model_prefetch import pin_modules, cleanup_prefetched_modules

    _load()
    if not hasattr(ops, "WritableWeight"):
        raise RuntimeError("Installed ComfyUI does not expose WritableWeight")
    g = torch.Generator().manual_seed(719)
    hk, hv = 8, 16
    def rand(*shape):
        return torch.randn(shape, generator=g)
    initial = rand(hv, 128, 128) * 0.1
    cpu_reference = initial.clone()
    q, k = [torch.nn.functional.normalize(rand(hk, 128)) for _ in range(2)]
    v, gate, beta = rand(hv, 128), -rand(hv).abs(), rand(hv).sigmoid()
    ref_out = torch.empty_like(v)
    inputs = tuple(x.to(device) for x in (q, k, v, gate, beta))
    out = torch.empty_like(inputs[2])
    pending = _pending(mm)
    records = []
    current = initial

    class StateModel(torch.nn.Module):
        comfy_writable = True
        def __init__(self):
            super().__init__()
            self.recurrent = ops.WritableWeight((hv, 128, 128), torch.float32)
            self.device = torch.device("cpu")
        def get_dtype(self):
            return torch.float32
        def get_dynamic_vram__units(self):
            return [self.recurrent], []

    for i in range(cycles):
        mm.throw_exception_if_processing_interrupted()
        # A new native state snapshot is loaded from the previous CPU
        # snapshot on every cycle. This exercises actual file-backed
        # writable state, not a retained private GPU tensor.
        snapshot = ModelState({"recurrent.weight": current}, {"step": i})
        patcher = None
        try:
            model = snapshot.load(StateModel(), device)
            patcher = snapshot.patcher
            if not patcher.is_dynamic() or not hasattr(model.recurrent, "_v"):
                raise RuntimeError("Expected native writable VBAR state")
            module = model.recurrent
            try:
                pin_modules([module], device)
                with module.access(device, write=True) as (storage, _):
                    gdn_step_out(storage, *inputs, out, pairing="grouped",
                                 layout="head_major", backend="strata")
                    del storage
            finally:
                # Explicit diagnostic synchronization before releasing the
                # prefetch pin. Production async state handling is not proven.
                torch.cuda.synchronize(device)
                cleanup_prefetched_modules(module, [module])
            _check_pending(mm, pending)
            gdn_step_out(cpu_reference, q, k, v, gate, beta, ref_out,
                         pairing="grouped", layout="head_major", backend="native")
            torch.testing.assert_close(out.cpu(), ref_out, atol=5e-6, rtol=5e-6)
            snapshot.flush()
            current = snapshot.tensors["recurrent.weight"].clone()
            torch.testing.assert_close(current, cpu_reference, atol=5e-6, rtol=5e-6)
            resident = _snapshot(patcher, device)
        finally:
            if patcher is None:
                patcher = snapshot.patcher
            try:
                snapshot.release()
            finally:
                if patcher is not None:
                    _unload(mm, patcher, device)
        after = _snapshot(patcher, device)
        if after["native_loaded_bytes"] != 0:
            raise RuntimeError("Writable state remained resident after native unload")
        records.append({"cycle": i + 1, "output_parity": True, "snapshot_parity": True,
                        "after_flush": resident, "after_unload": after})
    _check_pending(mm, pending)
    return {"status": "passed" if pending is not None else "inconclusive",
            "cases": records, "pending_cast_tracking_available": pending is not None,
            "scope": "native writable GDN state, explicit CPU snapshot/flush and reload; no speculative rollback"}


def run_suite(name, cycles):
    if name == "weights":
        return weights(cycles)
    if name == "leases":
        return leases(cycles)
    if name == "state":
        return state(cycles)
    raise ValueError("Unknown headless suite")

"""Native AIMDO raw uint8 bank acquisition, decoding, release and reclamation."""
import hashlib
import tempfile
from pathlib import Path

import torch

from ..packed import BLOCK_BYTES, PackedSpec, synthetic, dequantize, save_packed, load_packed, packed_gemv_out
from .probe import _pending, _check_pending, _snapshot
from .headless import _unload


@torch.no_grad()
def run_packed_probe(cycles):
    import comfy.ops as ops
    import comfy.model_management as mm
    import comfy.model_patcher as mp

    device = torch.device(mm.get_torch_device())
    pending = _pending(mm)
    cases = []
    for fmt in BLOCK_BYTES:
        mm.throw_exception_if_processing_interrupted()
        spec = PackedSpec(fmt, 512, 2048)
        raw = synthetic(spec, 71)
        digest = hashlib.sha256(raw.numpy().tobytes()).hexdigest()
        with tempfile.TemporaryDirectory(prefix="strata-packed-") as tmp:
            path = Path(tmp) / "bank.safetensors"
            save_packed(path, raw, spec)
            loaded, actual_spec = load_packed(path)
            if actual_spec != spec or not torch.equal(loaded, raw):
                raise RuntimeError("Packed safetensors roundtrip mismatch")
            # Clone to ordinary CPU storage; this test is about the native
            # cast ABI, not file-mapped weights or quantized tensor subclasses.
            loaded = loaded.clone()
        expected = dequantize(raw, spec)
        x = torch.linspace(-0.5, 0.5, spec.cols, device=device)
        out = torch.empty(1, spec.rows, device=device)
        ref = expected.double() @ x.cpu().double()
        bound = expected.double().abs() @ x.cpu().double().abs()

        class Bank(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.device = torch.device("cpu")
                self.bank = ops.manual_cast.Linear(spec.row_bytes, spec.rows,
                                                    bias=False, device="cpu", dtype=torch.uint8)
                self.bank.weight = torch.nn.Parameter(loaded, requires_grad=False)
            def get_dtype(self):
                return torch.uint8

        model = Bank()
        patcher = mp.CoreModelPatcher(model, device, torch.device("cpu"))
        records = []
        try:
            if not patcher.is_dynamic():
                raise RuntimeError("Expected dynamic native patcher")
            for i in range(cycles):
                mm.throw_exception_if_processing_interrupted()
                mm.load_models_gpu([patcher], memory_required=expected.nbytes * 3)
                with ops.CastBiasWeightContext(model.bank, dtype=torch.uint8, device=device,
                                               bias_dtype=torch.uint8, offloadable=True) as (weight, bias):
                    if bias is not None or weight is None:
                        raise RuntimeError("Unexpected packed bank")
                    spec.validate(weight)
                    if weight.device != device or not torch.equal(weight.cpu(), raw):
                        raise RuntimeError("Native lease changed packed bytes")
                    decoded = dequantize(weight, spec)
                    packed_gemv_out(weight, spec, x.view(1, -1), out)
                    result = out[0]
                    torch.testing.assert_close(decoded.cpu(), expected, rtol=0, atol=0)
                    if not torch.all((result.cpu().double() - ref).abs() <= 2e-5 * bound + 1e-5):
                        raise RuntimeError("Packed leased GEMV parity failed")
                    del weight, decoded, result
                torch.cuda.synchronize(device)
                _check_pending(mm, pending)
                resident = _snapshot(patcher, device)
                freed = patcher.partially_unload(patcher.offload_device, resident["native_loaded_bytes"]) if resident["native_loaded_bytes"] else 0
                torch.cuda.synchronize(device)
                after = _snapshot(patcher, device)
                records.append({"cycle": i+1, "byte_parity": True, "decode_parity": True,
                                "gemv_parity": True, "vbar_present": hasattr(model.bank, "_v"),
                                "after_cast": resident, "native_reported_freed_bytes": int(freed),
                                "after_unload": after})
        finally:
            _unload(mm, patcher, device)
        _check_pending(mm, pending)
        final = _snapshot(patcher, device)
        passed = (pending is not None and final["native_loaded_bytes"] == 0 and
                  all(c["vbar_present"] and c["native_reported_freed_bytes"] > 0 and
                      c["after_unload"]["native_loaded_bytes"] < c["after_cast"]["native_loaded_bytes"]
                      for c in records))
        cases.append({"format": fmt, "shape": [spec.rows, spec.cols], "sha256": digest,
                      "packed_bytes": raw.nbytes, "dense_bytes": expected.nbytes,
                      "safetensors_byte_parity": True, "cycles": records, "final": final,
                      "status": "passed" if passed else "inconclusive"})
        del x, out, expected, raw, loaded, model, patcher
    return {"status": "passed" if all(c["status"] == "passed" for c in cases) else "inconclusive",
            "cases": cases, "scope": "uint8 packed storage, fused packed GEMV and native lease; eager reference parity"}

"""Eager packed decode+GEMV baseline; deliberately not a fused kernel."""
import argparse
import json
import torch

from benchmarks.bench_moe_combine import measure
from strata_kitchen.packed import BLOCK_BYTES, PackedSpec, dequantize, synthetic


def run(args):
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (8, 9):
        raise RuntimeError("SM89 required")
    results = []
    for fmt in BLOCK_BYTES:
        for rows, cols in ((512, 2048), (2048, 512), (2048, 2048)):
            spec = PackedSpec(fmt, rows, cols)
            raw = synthetic(spec, 31).to(device)
            dense = dequantize(raw, spec)
            x = torch.linspace(-0.5, 0.5, cols, device=device)
            out = torch.empty(rows, device=device)
            def packed():
                torch.mv(dequantize(raw, spec), x, out=out)
            def resident():
                torch.mv(dense, x, out=out)
            def decode():
                dequantize(raw, spec)
            packed()
            expected = out.clone()
            resident()
            torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
            times = {}
            for name, fn in (("decode_only", decode), ("eager_decode_gemv", packed), ("resident_fp32_gemv", resident)):
                times[name] = measure(fn, device, args.iterations, args.repeats)
            results.append({"format": fmt, "rows": rows, "cols": cols,
                            "packed_bytes": raw.nbytes, "dense_bytes": dense.nbytes,
                            "compression_ratio": dense.nbytes / raw.nbytes, **times})
            del raw, dense, x, out, expected
    return {"scope": "eager reference decode and GEMV baselines; no fused packed kernel",
            "allocator": torch.cuda.get_allocator_backend(), "gpu": torch.cuda.get_device_name(device),
            "torch": str(torch.__version__), "iterations": args.iterations, "repeats": args.repeats,
            "results": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extension", help="Accepted for benchmark runner compatibility; not loaded")
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    if a.iterations < 1 or a.repeats < 1:
        p.error("Positive iterations and repeats required")
    print(json.dumps(run(a), indent=2))

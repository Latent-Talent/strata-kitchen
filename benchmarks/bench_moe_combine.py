"""Matched, warmed SM89 microbenchmark. Run as python -m benchmarks.bench_moe_combine."""
import argparse
import json
import os
import statistics
from time import perf_counter

import torch

from strata_kitchen import load_extension, moe_combine_out


def measure(call, device, iterations, repeats):
    for _ in range(30):
        call()
    torch.cuda.synchronize(device)
    samples = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(device)
        before = perf_counter()
        start.record()
        for _ in range(iterations):
            call()
        end.record()
        end.synchronize()
        samples.append({
            "stream_us": start.elapsed_time(end) * 1000 / iterations,
            "wall_us": (perf_counter() - before) * 1e6 / iterations,
        })
    return {key: statistics.median(s[key] for s in samples) for key in samples[0]}


def run(args):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Phase 1 benchmark requires an SM89 GPU")
    load_extension(args.extension)
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(42)
    results = []
    for t, k, h in [(1, 8, 2048), (4, 8, 2048), (16, 8, 2048), (128, 8, 2048), (512, 8, 2048)]:
        p = torch.randn((t, k, h), device=device, generator=g)
        w = torch.randn((t, k), device=device, generator=g)
        s = torch.randn((t, h), device=device, generator=g)
        native_out, accelerated_out = torch.empty_like(s), torch.empty_like(s)
        native = lambda: moe_combine_out(p, w, native_out, s, backend="native")
        accelerated = lambda: moe_combine_out(p, w, accelerated_out, s, backend="strata")
        native()
        accelerated()
        torch.testing.assert_close(native_out, accelerated_out, atol=5e-6, rtol=3e-6)
        # Alternate timing order across shapes to reduce systematic warm-cache bias.
        order = [("native", native), ("strata", accelerated)]
        if len(results) % 2:
            order.reverse()
        measurements = {name: measure(call, device, args.iterations, args.repeats)
                        for name, call in order}
        results.append({
            "tokens": t, "experts": k, "hidden": h,
            **measurements,
            "wall_speedup": measurements["native"]["wall_us"] / measurements["strata"]["wall_us"],
        })
        del native, accelerated, p, w, s, native_out, accelerated_out
    torch.cuda.synchronize(device)
    return {
        "scope": "isolated FP32 output reduction, not model throughput",
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "allocator": torch.cuda.get_allocator_backend(),
        "iterations": args.iterations, "repeats": args.repeats, "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", default=os.environ.get("STRATA_KITCHEN_EXTENSION"))
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not args.extension or args.iterations < 1 or args.repeats < 1:
        parser.error("Provide --extension or STRATA_KITCHEN_EXTENSION and positive iterations/repeats")
    print(json.dumps(run(args), indent=2))

"""Matched single-token recurrence benchmark, not a fused layer benchmark."""
import argparse
import json
import os

import torch

from benchmarks.bench_moe_combine import measure
from strata_kitchen import gdn_step_out, load_extension


def run(args):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Phase 1 benchmark requires SM89")
    load_extension(args.extension)
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(71)
    def rand(*shape):
        return torch.randn(shape, device=device, generator=g)
    results = []
    for hk, hv in ((8, 16), (16, 32), (16, 48)):
        initial = rand(128, hv, 128) * 0.1
        q = torch.nn.functional.normalize(rand(hk, 128))
        k = torch.nn.functional.normalize(rand(hk, 128))
        v, gate, beta = rand(hv, 128), -rand(hv).abs(), rand(hv).sigmoid()
        for layout in ("strata", "head_major"):
            source = initial if layout == "strata" else initial.transpose(0, 1).contiguous()
            states = {mode: source.clone() for mode in ("native", "strata")}
            outputs = {mode: torch.empty_like(v) for mode in states}
            def call(mode):
                return gdn_step_out(states[mode], q, k, v, gate, beta, outputs[mode],
                                    pairing="grouped", layout=layout, backend=mode)
            for mode in states:
                call(mode)
            torch.testing.assert_close(states["native"], states["strata"], atol=5e-6, rtol=5e-6)
            torch.testing.assert_close(outputs["native"], outputs["strata"], atol=5e-6, rtol=5e-6)
            order = list(states)
            if len(results) % 2:
                order.reverse()
            measurements = {}
            for mode in order:
                states[mode].copy_(source)
                measurements[mode] = measure(lambda: call(mode), device, args.iterations, args.repeats)
            results.append({"key_heads": hk, "value_heads": hv, "layout": layout,
                            "state_bytes": source.numel() * source.element_size(),
                            **measurements,
                            "wall_speedup": measurements["native"]["wall_us"] / measurements["strata"]["wall_us"]})
    return {"scope": "isolated FP32 single-token GDN recurrence; excludes projections, normalization and layout conversion",
            "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device), "allocator": torch.cuda.get_allocator_backend(),
            "iterations": args.iterations, "repeats": args.repeats, "results": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extension", default=os.environ.get("STRATA_KITCHEN_EXTENSION"))
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if not args.extension or args.iterations < 1 or args.repeats < 1:
        p.error("Provide an extension path and positive iterations/repeats")
    print(json.dumps(run(args), indent=2))

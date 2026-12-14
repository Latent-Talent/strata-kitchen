"""Packed fused GEMV vs eager decode and resident FP32, same bytes and activations."""
import argparse
import json
import torch

from benchmarks.bench_moe_combine import measure
from strata_kitchen import load_extension
from strata_kitchen.packed import BLOCK_BYTES, PackedSpec, dequantize, synthetic, packed_gemv_out


def run(args):
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (8, 9):
        raise RuntimeError("SM89 required")
    load_extension(args.extension)
    torch.set_float32_matmul_precision("highest")
    results = []
    for fmt in BLOCK_BYTES:
        for rows, cols, tokens in ((512,2048,1),(2048,512,1),(2048,2048,1),(512,2048,4),(2048,512,16)):
            spec = PackedSpec(fmt, rows, cols)
            raw = synthetic(spec, 31).to(device)
            dense = dequantize(raw, spec)
            g = torch.Generator(device=device).manual_seed(77)
            x = torch.randn(tokens, cols, generator=g, device=device)
            out = torch.empty(tokens,rows, device=device)
            def eager():
                packed_gemv_out(raw,spec,x,out,backend="native")
            def fused():
                packed_gemv_out(raw,spec,x,out)
            def resident():
                torch.mm(x,dense.t(),out=out)
            reference = x.double() @ dense.double().t()
            bound = x.double().abs() @ dense.double().abs().t()
            for fn in (eager,fused,resident):
                fn()
                if not torch.all((out.double()-reference).abs() <= 2e-5*bound+1e-5):
                    raise RuntimeError("Packed benchmark parity failed")
            order = [("eager_decode_gemv", eager), ("fused_packed",fused), ("resident_fp32_gemv",resident)]
            if len(results)%2: order.reverse()
            times = {name:measure(fn,device,args.iterations,args.repeats) for name,fn in order}
            results.append({"format":fmt,"rows":rows,"cols":cols,"tokens":tokens,
                            "packed_bytes":raw.nbytes,"dense_bytes":dense.nbytes,
                            "compression_ratio":dense.nbytes/raw.nbytes,
                            "fused_vs_eager":times["eager_decode_gemv"]["wall_us"]/times["fused_packed"]["wall_us"],
                            "fused_vs_resident":times["resident_fp32_gemv"]["wall_us"]/times["fused_packed"]["wall_us"], **times})
            del raw,dense,x,out,reference,bound
    return {"scope":"same-bank FP32 activation packed dot products; not routed fused experts or LLM throughput",
            "allocator":torch.cuda.get_allocator_backend(),"gpu":torch.cuda.get_device_name(device),
            "torch":str(torch.__version__),"iterations":args.iterations,"repeats":args.repeats,"results":results}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extension",required=True)
    p.add_argument("--iterations",type=int,default=200)
    p.add_argument("--repeats",type=int,default=5)
    a=p.parse_args()
    if a.iterations<1 or a.repeats<1: p.error("Positive iterations and repeats required")
    print(json.dumps(run(a),indent=2))

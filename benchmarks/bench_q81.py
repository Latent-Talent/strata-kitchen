"""Q8_1 DP4A expert layer vs qualified grouped FP32 path, matched weights/routes."""
import argparse,json,statistics
from time import perf_counter
import torch
from benchmarks.bench_moe_combine import measure
from strata_kitchen import load_extension
from strata_kitchen.routed import ExpertSpec,make_bank,inputs,grouped_out,check_parity,host_plan
from strata_kitchen.q81 import q81_workspace,q81_moe_out,staged_reference,quantize_reference


def measure_interleaved(paths,dev,iterations,repeats):
    """Rotate order across rounds; publish per-round values, not only minima."""
    samples={name:[] for name,_ in paths}
    for _,fn in paths:
        for _ in range(30):fn()
    torch.cuda.synchronize(dev)
    for rep in range(repeats):
        offset=rep%len(paths)
        order=paths[offset:]+paths[:offset]
        if rep%2:order=list(reversed(order))
        for name,fn in order:
            for _ in range(5):fn()
            torch.cuda.synchronize(dev)
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            before=perf_counter()
            start.record()
            for _ in range(iterations):fn()
            end.record()
            end.synchronize()
            samples[name].append({"stream_us":start.elapsed_time(end)*1000/iterations,
                                  "wall_us":(perf_counter()-before)*1e6/iterations})
    return {name:{"stream_us":statistics.median(s["stream_us"] for s in ss),
                  "wall_us":statistics.median(s["wall_us"] for s in ss),
                  "samples":ss} for name,ss in samples.items()}


def graph_timings(paths,dev,out,iterations,repeats):
    # Standalone Torch allocations only. Never retain a graph across an AIMDO lease.
    stream=torch.cuda.Stream(device=dev)
    graphs=[]
    try:
        for name,fn in paths:
            fn()
            expected=out.clone()
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream):
                for _ in range(3):fn()
            torch.cuda.current_stream(dev).wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            graphs.append((name,graph))
            with torch.cuda.graph(graph,stream=stream):
                fn()
            graph.replay()
            check_parity(out,expected)
        return measure_interleaved([(name,g.replay) for name,g in graphs],dev,iterations,repeats)
    finally:
        torch.cuda.synchronize(dev)
        for _,g in graphs:g.reset()


def run(args):
    dev=torch.device("cuda",torch.cuda.current_device())
    if torch.cuda.get_device_capability(dev)!=(8,9):raise RuntimeError("SM89 required")
    load_extension(args.extension)
    results=[]
    for gu,experts in (("Q4_K",32),("IQ4_XS",32),("IQ3_S",32),("IQ3_S",256)):
        spec=ExpertSpec(experts,2048,512,gu,"Q4_K")
        cpu=make_bank(spec)
        raw=cpu.to(dev)
        configs=((1,"spread"),(4,"hot"),(4,"spread"),(16,"hot"),(16,"spread")) if experts==32 else ((1,"spread"),(4,"spread"),(16,"spread"),(64,"spread"))
        for t,pattern in configs:
            x,ids,scores=inputs(spec,t,8,pattern=pattern)
            a,i,w=(v.to(dev) for v in (x,ids,scores))
            plan,mid,parts,out,xq,hq=q81_workspace(spec,t,8,dev)
            def f1():grouped_out(raw,spec,a,i,w,plan,mid,parts,out,tile=1)
            def f4():grouped_out(raw,spec,a,i,w,plan,mid,parts,out,tile=4)
            def q1():q81_moe_out(raw,spec,a,i,w,plan,mid,parts,out,xq,hq,tile=1)
            def q4():q81_moe_out(raw,spec,a,i,w,plan,mid,parts,out,xq,hq,tile=4)
            def g1():q81_moe_out(raw,spec,a,i,w,plan,mid,parts,out,xq,hq,tile=1,group32=True)
            def g4():q81_moe_out(raw,spec,a,i,w,plan,mid,parts,out,xq,hq,tile=4,group32=True)
            def s8_1():q81_moe_out(raw,spec,a,i,w,plan,mid,parts,out,xq,hq,tile=1,group32=True,fused_subwarp=8)
            def s8_4():q81_moe_out(raw,spec,a,i,w,plan,mid,parts,out,xq,hq,tile=4,group32=True,fused_subwarp=8)
            def s16_1():q81_moe_out(raw,spec,a,i,w,plan,mid,parts,out,xq,hq,tile=1,group32=True,fused_subwarp=16)
            def s16_4():q81_moe_out(raw,spec,a,i,w,plan,mid,parts,out,xq,hq,tile=4,group32=True,fused_subwarp=16)
            fused=[("fused8_1",s8_1),("fused8_4",s8_4),("fused16_1",s16_1),("fused16_4",s16_4)]
            quant_paths=[("q81_1",q1),("q81_4",q4),("group32_1",g1),("group32_4",g4)]+fused
            f1(); fp=out.clone()
            errors={}
            for name,fn in quant_paths:
                fn()
                # Validate the first token against the independently decoded
                # quantized input and intermediate image, not FP32 inference.
                m,p,y=staged_reference(cpu,spec,xq[:1].cpu(),hq[:8].cpu(),ids[:1],scores[:1])
                errors[name]={"gate_up":check_parity(mid[:1],m),"parts":check_parity(parts[:1],p),
                    "output":check_parity(out[:1],y),
                    "activation_quantization_delta":((out-fp).abs().amax(-1)/fp.abs().amax(-1).clamp_min(1)).max().item(),
                    "input_code_bytes_different":int((xq.cpu()!=quantize_reference(x)).sum()),
                    "mid_code_bytes_different":int((hq.cpu()!=quantize_reference(mid.reshape(-1,spec.intermediate).cpu())).sum())}
                if errors[name]["input_code_bytes_different"] or errors[name]["mid_code_bytes_different"]:
                    raise RuntimeError("Q8_1 benchmark code parity failed: "+name)
            order=[("fp32_1",f1),("fp32_4",f4)]+quant_paths
            if len(results)%2:order.reverse()
            times=measure_interleaved(order,dev,args.iterations,args.repeats)
            graph={}
            if experts==256 and t<=4:
                graph=graph_timings(order,dev,out,args.iterations,args.repeats)
            best_fused=min((name for name,_ in fused),key=lambda name:times[name]["wall_us"])
            best_prior=min((name for name,_ in order if not name.startswith("fused")),key=lambda name:times[name]["wall_us"])
            auto="q81_1" if t==1 else "q81_4"
            baseline=min(times["fp32_1"]["wall_us"],times["fp32_4"]["wall_us"])
            groups,_,_=host_plan(ids,spec.experts)
            results.append({"gate_up_format":gu,"down_format":"Q4_K","tokens":t,"routing":pattern,"top_k":8,
                "experts":experts,"hidden":2048,"intermediate":512,"active_groups":len(groups),
                "q81_extra_scratch_bytes":xq.nbytes+hq.nbytes,"packed_bytes":raw.nbytes,
                "auto_tile":auto,"auto_speedup_vs_best_fp32":baseline/times[auto]["wall_us"],
                "best_q81_speedup_vs_best_fp32":baseline/min(times["q81_1"]["wall_us"],times["q81_4"]["wall_us"]),
                "best_group32_speedup_vs_best_fp32":baseline/min(times["group32_1"]["wall_us"],times["group32_4"]["wall_us"]),
                "best_group32_speedup_vs_best_q81":min(times["q81_1"]["wall_us"],times["q81_4"]["wall_us"])/min(times["group32_1"]["wall_us"],times["group32_4"]["wall_us"]),
                "best_fused_variant":best_fused,"best_prior_variant":best_prior,
                "best_fused_speedup_vs_best_prior":times[best_prior]["wall_us"]/times[best_fused]["wall_us"],
                "graph_replay":graph,"errors":errors,**times})
            del a,i,w,plan,mid,parts,out,xq,hq,fp
        del raw,cpu
    return {"scope":"synthetic Q8_1 grouped expert layer; interleaved separate vs fused SwiGLU quantization, standalone graph replay, not upstream bitwise dot parity or LLM throughput",
        "allocator":torch.cuda.get_allocator_backend(),"gpu":torch.cuda.get_device_name(dev),"torch":str(torch.__version__),
        "iterations":args.iterations,"repeats":args.repeats,"results":results}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extension",required=True);p.add_argument("--iterations",type=int,default=200);p.add_argument("--repeats",type=int,default=5)
    a=p.parse_args()
    if a.iterations<1 or a.repeats<1:p.error("Positive iterations and repeats required")
    print(json.dumps(run(a),indent=2))

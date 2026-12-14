"""Strata-style grouped FP32 routed MoE vs previously qualified packed GEMV."""
import argparse
import json
import torch
from benchmarks.bench_moe_combine import measure
from strata_kitchen import load_extension
from strata_kitchen.routed import (
    ExpertSpec,make_bank,inputs,workspace,grouped_out,sequential_out,check_parity,host_plan,
)


def run(args):
    dev=torch.device("cuda",torch.cuda.current_device())
    if torch.cuda.get_device_capability(dev)!=(8,9):
        raise RuntimeError("SM89 required")
    load_extension(args.extension)
    results=[]
    # One hot and one spread pattern at verification lengths, plus decode.
    configs=[(1,"spread"),(4,"hot"),(4,"spread"),(16,"hot"),(16,"spread")]
    for gu,down in (("Q4_K","Q4_K"),("IQ4_XS","Q4_K"),("IQ3_S","Q4_K")):
        spec=ExpertSpec(32,2048,512,gu,down)
        raw=make_bank(spec).to(dev)
        for tokens,pattern in configs:
            x,ids,scores=inputs(spec,tokens,8,pattern=pattern)
            groups,starts,_=host_plan(ids,spec.experts)
            host_ids=ids.tolist()
            a,i,w=(v.to(dev) for v in (x,ids,scores))
            plan,mid,parts,out=workspace(spec,tokens,8,dev)
            scratch=torch.empty(1,2*spec.intermediate,device=dev)
            def sequential():
                sequential_out(raw,spec,a,host_ids,w,mid,parts,out,scratch)
            def grouped1():
                grouped_out(raw,spec,a,i,w,plan,mid,parts,out,tile=1)
            def grouped4():
                grouped_out(raw,spec,a,i,w,plan,mid,parts,out,tile=4)
            sequential()
            expected=out.clone()
            expected_parts=parts.clone()
            errors={}
            for name,fn in (("grouped_1",grouped1),("grouped_4",grouped4)):
                fn()
                errors[name]={"output":check_parity(out,expected),
                              "parts":check_parity(parts,expected_parts)}
            # The sequential path has 2 GEMVs per route, Python overhead and
            # separate SwiGLU; cap its iteration count and record it.
            it=min(args.iterations,20)
            rep=min(args.repeats,3)
            times={"sequential":measure(sequential,dev,it,rep)}
            order=[("grouped_1",grouped1),("grouped_4",grouped4)]
            if len(results)%2:order.reverse()
            for name,fn in order:
                times[name]=measure(fn,dev,args.iterations,args.repeats)
            results.append({"gate_up_format":gu,"down_format":down,"experts":spec.experts,
                            "hidden":spec.hidden,"intermediate":spec.intermediate,
                            "tokens":tokens,"top_k":8,"routing":pattern,"active_groups":len(groups),
                            "group_sizes":[b-a for a,b in zip(starts,starts[1:])],
                            "packed_bytes":raw.nbytes,"workspace_bytes":sum(v.nbytes for v in (plan,mid,parts,out)),
                            "sequential_iterations":it,"sequential_repeats":rep,
                            "normalized_max_error":errors,
                            "grouped_4_vs_sequential":times["sequential"]["wall_us"]/times["grouped_4"]["wall_us"],
                            "grouped_4_vs_grouped_1":times["grouped_1"]["wall_us"]/times["grouped_4"]["wall_us"],
                            **times})
            del a,i,w,plan,mid,parts,out,scratch,expected,expected_parts
        del raw
    return {"scope":"synthetic mixed-format routed expert layer, same FP32 activations; not upstream Strata Q8_1 or end-to-end throughput",
            "allocator":torch.cuda.get_allocator_backend(),"gpu":torch.cuda.get_device_name(dev),
            "torch":str(torch.__version__),"iterations":args.iterations,"repeats":args.repeats,"results":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extension",required=True)
    p.add_argument("--iterations",type=int,default=200)
    p.add_argument("--repeats",type=int,default=5)
    a=p.parse_args()
    if a.iterations<1 or a.repeats<1:p.error("Positive iterations and repeats required")
    print(json.dumps(run(a),indent=2))

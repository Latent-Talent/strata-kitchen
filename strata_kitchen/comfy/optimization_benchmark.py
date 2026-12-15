"""One-load second-round optimization benchmark; previous suite retained."""
import gc,logging,statistics,traceback
from time import perf_counter
import torch
import torch.nn.functional as F
from .qwen4_model import RequestState,causal_conv
from .autonomous_benchmark import (configure,sync,parity,prefill_case,generate_window,
    prefill_sequence,same_output,QualificationFailure,operation_profile,begin_trace,commit_prefix,fork_state)
from .prompt_benchmark import generate,pick,SUITE
from ..tokenizer import encode_chat
from ..q81 import q81_out
log=logging.getLogger(__name__)

POLICIES={"control":("fp32_window",1,False),"tile2":("fp32_window",2,False),
          "tile4":("fp32_window",4,False),"tile8":("fp32_window",8,False),
          "fused_gdn":("fp32_window",1,True),"tile4_fused":("fp32_window",4,True),
          "tile8_fused":("fp32_window",8,True),"fast_control":("fast_window",1,False),
          "fast_tile4_fused":("fast_window",4,True),
          "runtime":("fp32_window",1,False),"runtime_tile4_fused":("fp32_window",4,True),
          "fast_runtime":("fast_window",1,False),"fast_runtime_tile4_fused":("fast_window",4,True),
          "runtime_hc":("fp32_window",4,True),"runtime_hc_gqa":("fp32_window",4,True),
          "fast_runtime_hc":("fast_window",4,True),
          "runtime_hc_reuse":("fp32_window",4,True),"runtime_hc_reuse_route":("fp32_window",4,True)}

def policy(model,name):
    mode,tile,fused=POLICIES[name]
    configure(model,mode);model.dense_tile=tile;model.fused_gdn=fused
    model.runtime_optimized="runtime" in name
    model.fused_hc="_hc" in name
    model.reuse_workspace="_reuse" in name
    model.fast_routing=name.endswith("_route")
    if name.endswith("_gqa"):model.attention_mode="gqa"

def timing(fn,device,n=20):
    fn();torch.cuda.synchronize(device)
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start=perf_counter();a.record()
    for _ in range(n):fn()
    b.record();b.synchronize()
    return {"stream_us":a.elapsed_time(b)*1000/n,"wall_us":(perf_counter()-start)*1e6/n}

def dense_gate(model,check):
    import comfy.ops as ops
    result=[]
    for slab,name in ((model.blocks[0],"attn_qkv_gate.weight"),(model.blocks[0],"hc_attn_up.weight"),(model.head,"output.weight")):
        e=slab.entries[name];cols,rows=e.shape
        with ops.CastBiasWeightContext(slab.bank,input=None,dtype=torch.uint8,device=model.compute_device,bias_dtype=torch.uint8,offloadable=True) as (raw,bias):
            if bias is not None or raw.device!=model.compute_device:raise RuntimeError("Invalid dense gate lease")
            w=raw.reshape(-1)[e.offset:e.offset+e.size].view(rows,-1)
            for n in (1,2,4,8,16,64):
                check();x=torch.randn(n,cols,device=raw.device,generator=torch.Generator(device=raw.device).manual_seed(n+42))*0.1
                q=torch.empty(n,cols//32*36,device=raw.device,dtype=torch.uint8);q81_out(x,q)
                ref=torch.empty(n,rows,device=raw.device);out=torch.empty_like(ref)
                fmt=("Q8_0","Q4_0","IQ4_NL").index(e.fmt)
                for codes in (None,q):
                    torch.ops.strata_kitchen.dense32_out(w,x,ref,codes,fmt,1)
                    for tile in (1,2,4,8):
                        def run():torch.ops.strata_kitchen.dense32_out(w,x,out,codes,fmt,tile)
                        run();torch.testing.assert_close(out,ref,rtol=2e-5,atol=2e-5)
                        result.append({"tensor":name,"tokens":n,"tile":tile,"activation":"fp32" if codes is None else "q81",
                            "max_error":(out-ref).abs().max().item(),"timing":timing(run,raw.device,5 if rows>65536 else 20)})
                        del run
            del w,raw,x,q,ref,out,codes
    return result

def fused_gate(model,check):
    dev=model.compute_device;hk,hv=model.hk,model.hv;C=(2*hk+hv)*128
    rows=[]
    for n in (1,2,4,8,64,256):
        check();rng=torch.Generator(device=dev).manual_seed(541+n)
        rand=lambda *shape:torch.randn(*shape,device=dev,generator=rng)*0.1
        x,w,hist=rand(n,C),rand(C,4),rand(3,C)
        q=torch.empty(n,hk,128,device=dev);k=torch.empty_like(q);v=torch.empty(n,hv,128,device=dev)
        def eager():
            y,_=causal_conv(x,w,hist);a,b,c=F.silu(y).split((hk*128,hk*128,hv*128),-1)
            a=a.reshape(n,hk,128);b=b.reshape_as(a)
            return a*torch.rsqrt(a.square().sum(-1,keepdim=True)+model.eps),b*torch.rsqrt(b.square().sum(-1,keepdim=True)+model.eps),c.reshape_as(v)
        def fused():torch.ops.strata_kitchen.gdn_prepare_out(x,w,hist,q,k,v,model.eps)
        expected=eager();fused()
        for a,b in zip((q,k,v),expected):torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
        data,z,gamma=rand(n,hv,128),rand(n,hv,128),rand(128);out=torch.empty_like(data)
        def eager_finish():return data*torch.rsqrt(data.square().mean(-1,keepdim=True)+model.eps)*gamma*z.sigmoid()
        def fused_finish():torch.ops.strata_kitchen.gdn_finish_out(data,z,gamma,out,model.eps)
        fused_finish();torch.testing.assert_close(out,eager_finish(),atol=2e-6,rtol=2e-5)
        rows.append({"tokens":n,"prepare_eager":timing(eager,dev),"prepare_fused":timing(fused,dev),
            "finish_eager":timing(eager_finish,dev),"finish_fused":timing(fused_finish,dev)})
    return rows

def hc_gate(model,check):
    from .qwen4_model import rms
    rows=[]
    for n in (1,4,16,64,256):
        check()
        dev=model.compute_device
        h=torch.randn(n,4,2048,device=dev)
        w=torch.randn(4,2048,device=dev)
        gate=torch.randn_like(h)
        y=torch.randn(n,2048,device=dev)
        inj=torch.randn(n,260,device=dev)[:,-4:]
        norm=torch.empty_like(h);mixed=torch.empty_like(y);out=torch.empty_like(h)
        def eager():
            a=rms(h,w,model.eps)
            return a,(a*gate.sigmoid()).mean(1),h+y[:,None,:]*(2*inj.sigmoid())[:,:,None]
        def fused():
            torch.ops.strata_kitchen.hc_norm_out(h,w,norm,model.eps)
            torch.ops.strata_kitchen.hc_mix_out(norm,gate,mixed)
            torch.ops.strata_kitchen.hc_combine_out(h,y,inj,out)
        fused()
        for a,b in zip((norm,mixed,out),eager()):
            torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-5)
        rows.append({"tokens":n,"eager":timing(eager,dev),"fused":timing(fused,dev)})
    return rows

def greedy(model,ids,stops,max_new,check):
    if len(ids)<=model.max_batch:return generate(model,ids,stops,max_new,check)
    if len(ids)+max_new>model.max_context:raise ValueError("Context budget exceeded")
    state=RequestState();sync(model);start=perf_counter()
    y,_=prefill_sequence(model,ids,state,check,512,False);sync(model)
    prefill=perf_counter()-start;token=pick(y);ttft=perf_counter()-start
    output=[];stop=None;rounds=[]
    while len(output)<max_new:
        check()
        if token in stops:stop=token;break
        output.append(token)
        if len(output)==max_new:break
        t=perf_counter();y,_=model([token],state,check);token=pick(y)
        rounds.append({"kept":1,"wall_ms":(perf_counter()-t)*1000})
    sync(model);elapsed=perf_counter()-start;dec=max(0.,elapsed-ttft)
    return {"generated_ids":output,"stop_id":stop,"rounds":rounds,"prefill_seconds":prefill,
        "ttft_seconds":ttft,"decode_seconds":dec,"total_seconds":elapsed,
        "prefill_tokens_per_second":len(ids)/prefill,"decode_tokens_per_second":(len(output)-1)/dec if len(output)>1 and dec>0 else None,
        "draft_tried":0,"draft_accepted":0,"target_calls":len(rounds),"target_token_rows":len(rounds),"draft_seed_seconds":0.0}

def run_optimization(model,tokenizer,stops,prompt,max_new,run_suite,repeats,include_fast,temperature,
                     check,save,report,snapshot,profile="optimization",guard=lambda:None):
    if not 1<=max_new<=1024 or not 0<=temperature<=2:raise ValueError("Invalid generation settings")
    reps=min(2,repeats);cases=[];report["prompt_benchmarks"]=[]
    report["autonomous"]={"profile":profile,"effective_repeats":reps,"cases":cases,
        "scope":"new kernels and longer bounded context; same native model owner",
        "deferred":["QSA beyond all-visible budget","full-model CUDA graph across native leases","independent engine oracle","speculative sampling"]}
    summary=report["autonomous"]
    def case(name,fn,requires=True):
        check();rec={"name":name,"status":"running"};cases.append(rec);save()
        if not requires:rec.update(status="skipped",reason="Prerequisite failed");save();return None
        log.warning("Strata optimization case %s: %s",len(cases),name)
        start=perf_counter();torch.cuda.reset_peak_memory_stats(model.compute_device)
        try:
            result=fn();sync(model);guard();rec.update(status="passed",result=result)
        except (QualificationFailure,AssertionError,ValueError) as exc:
            sync(model);guard();result=None
            rec.update(status="failed",error=str(exc),traceback=traceback.format_exc())
        except BaseException as exc:
            rec.update(status="fatal",error=str(exc));raise
        finally:
            rec["seconds"]=perf_counter()-start
            rec["peak_torch_allocated_bytes"]=int(torch.cuda.max_memory_allocated(model.compute_device))
            rec["peak_torch_reserved_bytes"]=int(torch.cuda.max_memory_reserved(model.compute_device))
            rec["residency"]=snapshot();save()
        return result
    texts=[prompt.strip()]+(list(SUITE) if run_suite else [])
    prompts=[]
    for text in texts:
        if not text:raise ValueError("Empty prompt")
        rendered,ids=encode_chat(tokenizer,text)
        if len(ids)+max_new>model.max_context:raise ValueError("Prompt exceeds bounded context")
        prompts.append((text,rendered,ids))
    primary=prompts[0][2]
    # The parity profile focuses on new full-runtime changes; the older
    # optimization profile still independently measures dense/GDN kernels.
    if profile=="long_context":
        candidates=["runtime_hc","runtime_hc_reuse","runtime_hc_reuse_route"]
    elif profile=="streamline":
        candidates=["runtime_hc","runtime_hc_reuse","runtime_hc_reuse_route"]
    elif profile=="stride":
        from ..ops import extension_available
        if not all(extension_available(op) for op in ("hc_norm_out","hc_mix_out","hc_combine_out")):
            raise RuntimeError("Rebuild Strata CUDA extension for stride profile and restart")
        hc_ok=case("fused_hc_parity",lambda:hc_gate(model,check)) is not None
        candidates=["runtime_tile4_fused"]
        if hc_ok:candidates+=["runtime_hc","runtime_hc_gqa"]
        if include_fast and hc_ok:candidates+=["fast_runtime_hc"]
    elif profile=="parity":
        candidates=["control","runtime","tile4_fused","runtime_tile4_fused"]
        if include_fast:candidates+=["fast_control","fast_runtime","fast_tile4_fused","fast_runtime_tile4_fused"]
    else:
        dense_ok=case("dense_tiles_actual_weights",lambda:dense_gate(model,check)) is not None
        gdn_ok=case("fused_gdn_prepare_finish",lambda:fused_gate(model,check)) is not None
        candidates=[name for name,(_,tile,fused) in POLICIES.items()
            if "_hc" not in name and (tile==1 or dense_ok) and (not fused or gdn_ok) and (include_fast or not name.startswith("fast"))]
    summary["screened_policies"]=candidates
    body=tokenizer.encode("The sky appears blue because air molecules scatter short wavelengths of sunlight. ",add_special_tokens=False)
    invalid=set()
    for n in ((128,1024,4096) if profile=="long_context" else (64,256,1024) if profile in ("parity","stride","streamline") else (64,256,512,1024,2048)):
        if n>model.max_context or not body:continue
        ids=(body*((n+len(body)-1)//len(body)))[:n]
        policy(model,"runtime_hc" if profile in ("streamline","long_context") else "runtime_tile4_fused" if profile=="stride" else "control")
        ref,_=prefill_case(model,ids,min(256,model.max_batch),check)
        for name in candidates:
            if n>512 and profile not in ("parity","stride","streamline","long_context") and name not in ("control","tile4_fused","tile8_fused","fast_tile4_fused"):continue
            policy(model,name)
            for chunk in ((128,256,512) if n>=512 else (min(n,model.max_batch),)):
                if chunk>model.max_batch or chunk>n:continue
                def run():
                    samples=[];errs=[]
                    for _ in range(reps):
                        y,t=prefill_case(model,ids,chunk,check);samples.append(t);errs.append(parity(y,ref))
                    if not name.startswith("fast") and any(e["normalized_max_error"]>0.005 or not e["argmax_equal"] for e in errs):raise QualificationFailure("Prefill logit parity failed")
                    return {"policy":name,"tokens":n,"chunk":chunk,"samples":samples,"parity":errs}
                if case(f"prefill/{name}/{n}/chunk{chunk}",run) is None:invalid.add(name)
    policy(model,"runtime_hc" if profile in ("streamline","long_context") else "runtime_tile4_fused" if profile=="stride" else "control")
    controls=[case(f"control/prompt{i}",lambda:greedy(model,ids,stops,max_new,check)) for i,(_,_,ids) in enumerate(prompts)]
    ranked=[]
    for name in candidates:
        policy(model,name);runs=[]
        for i,(_,_,ids) in enumerate(prompts):
            if controls[i] is None:continue
            data=case(f"greedy/{name}/prompt{i}",lambda:greedy(model,ids,stops,max_new,check),name not in invalid)
            if data is not None:
                data["same_as_control"]=same_output(controls[i],data);runs.append(data);save()
        exact=len(runs)==len(prompts) and all(v["same_as_control"] for v in runs)
        rates=[v["decode_tokens_per_second"] for v in runs if v["decode_tokens_per_second"] is not None]
        ranked.append({"policy":name,"all_exact":exact,"runs":len(runs),"median_decode_tps":statistics.median(rates) if rates else None})
    ranked.sort(key=lambda a:(not a["all_exact"],-(a["median_decode_tps"] or 0)))
    summary["policy_ranking"]=ranked
    chosen=next((a["policy"] for a in ranked if a["all_exact"] and not a["policy"].startswith("fast")), "control")
    summary["selected_target"]=chosen;policy(model,chosen)
    summary["runtime_optimized"]=model.runtime_optimized
    def prefix_candidate():
        prefix=primary[:min(8,len(primary)-4)];win=primary[len(prefix):len(prefix)+4]
        if len(prefix)<2 or len(win)!=4:raise ValueError("Prompt too short for prefix test")
        initial=RequestState();model(prefix,initial,check);res=[]
        for keep in (1,2,3,4):
            a=fork_state(initial);b=fork_state(initial)
            start=begin_trace(a);model(win,a,check,all_logits=True)
            commit_prefix(a,start,win,keep,model.ple_hash.ngram-1,reuse_kv=model.runtime_optimized)
            model(win[:keep],b,check)
            ya,ha=model([primary[-1]],a,check);yb,hb=model([primary[-1]],b,check)
            p=parity(ya,yb);q=parity(ha.flatten(1),hb.flatten(1))
            if p["normalized_max_error"]>0.005 or q["normalized_max_error"]>0.005 or not p["argmax_equal"]:raise QualificationFailure("Candidate prefix parity failed")
            res.append({"keep":keep,"logits":p,"hidden":q})
        return res
    prefix_ok=case("selected_target_forced_prefix",prefix_candidate) is not None
    if not prefix_ok and chosen!="control":
        summary["target_rejected_for_prefix"]=chosen
        chosen="control";summary["selected_target"]=chosen;policy(model,chosen)
        summary["runtime_optimized"]=False
        prefix_ok=case("control_forced_prefix_fallback",prefix_candidate) is not None
    strategies=[(4,None),(8,None),("cost",None)] if profile=="long_context" else [(2,None),(4,None),(8,None),("cost",None)] if profile=="streamline" else [(1,None),(2,None),(4,None),(8,None),("adaptive",None)]
    if include_fast:strategies.extend([(4,"fast"),("cost","fast")] if profile in ("streamline","long_context") else [(2,"fast"),(4,"fast"),("adaptive","fast")])
    for idx,(text,rendered,ids) in enumerate(prompts):
        policy(model,chosen);item={"prompt":text,"rendered_prompt":rendered,"prompt_ids":ids,"prompt_tokens":len(ids),"runs":[]}
        report["prompt_benchmarks"].append(item);save()
        for rep in range(reps):
            ref=case(f"prompt{idx}/greedy/r{rep}",lambda:greedy(model,ids,stops,max_new,check))
            if ref is None:continue
            def add(data,kind):
                data.update(mode=chosen,kind=kind,repeat=rep,response=tokenizer.decode(data["generated_ids"],skip_special_tokens=True),
                    acceptance=data["draft_accepted"]/data["draft_tried"] if data["draft_tried"] else None)
                item["runs"].append(data);save()
                log.warning("Strata %s %s %.2f t/s: %s",idx+1,kind,data["decode_tokens_per_second"] or 0,data["response"])
            add(ref,"greedy")
            for depth,draft_mode in (strategies if rep%2==0 else list(reversed(strategies))):
                kind=f"mtp_{depth}_{draft_mode or 'same'}"
                data=case(f"prompt{idx}/{kind}/r{rep}",lambda:generate_window(model,ids,stops,max_new,check,depth,"prefix",draft_mode),prefix_ok)
                if data is None:continue
                data["same_as_greedy"]=same_output(ref,data)
                data["speedup_vs_greedy"]=ref["decode_seconds"]/data["decode_seconds"] if data["same_as_greedy"] and data["decode_seconds"]>0 else None
                add(data,kind)
            if temperature>0 and len(ids)<=model.max_batch:
                data=case(f"prompt{idx}/sampled/r{rep}",lambda:generate(model,ids,stops,max_new,check,temperature=temperature))
                if data is not None:add(data,"sampled")
    if profile=="long_context":
        # Real long prompts and full-length forced continuation are separate.
        # Forced continuation ignores EOS only for throughput, not chat quality.
        policy(model,chosen)
        paragraphs=[
            "Design a distributed file indexing service with idempotent jobs, crash recovery, bounded queues and incremental updates.",
            "Explain the tradeoffs of caching, storage layout, concurrency, retries, and failure detection in detail.",
            "Use clear examples, pseudocode, and explicit assumptions. Consider deployment, security, tests, and monitoring."
        ]
        corpus=" ".join(paragraphs)
        for length in (2048,4096,6144):
            for budget in (256,512,1024):
                if length+budget>model.max_context:continue
                if budget>max_new:continue
                raw=tokenizer.encode(corpus,add_special_tokens=False)
                text=tokenizer.decode((raw*((length+len(raw)-1)//len(raw)))[:length-64],skip_special_tokens=True)+"\nWrite a comprehensive technical design with detailed examples."
                rendered,ids=encode_chat(tokenizer,text)
                if len(ids)+budget>model.max_context:continue
                item={"prompt":text,"rendered_prompt":rendered,"prompt_ids":ids,"prompt_tokens":len(ids),"requested_output":budget,"runs":[]}
                report["prompt_benchmarks"].append(item);save()
                ref=case(f"sustained/{length}/{budget}/greedy",lambda:greedy(model,ids,set(),budget,check))
                if ref is None:continue
                ref.update(mode=chosen,kind="sustained_greedy",repeat=0,response=tokenizer.decode(ref["generated_ids"],skip_special_tokens=True))
                item["runs"].append(ref);save()
                for depth in (4,8):
                    data=case(f"sustained/{length}/{budget}/mtp{depth}",lambda:generate_window(model,ids,set(),budget,check,depth,"prefix",prefill_chunk=128),prefix_ok)
                    if data is None:continue
                    data.update(mode=chosen,kind=f"sustained_mtp{depth}",repeat=0,response=tokenizer.decode(data["generated_ids"],skip_special_tokens=True),same_as_greedy=same_output(ref,data))
                    item["runs"].append(data);save()
                    if not data["same_as_greedy"]:raise QualificationFailure("Long context speculative output mismatch")
    elif model.max_context>=1024+max_new:
        policy(model,chosen)
        text=("The sky appears blue because air molecules scatter short wavelengths of sunlight. "*80)+"\nSummarize the preceding passage in one sentence."
        rendered,ids=encode_chat(tokenizer,text)
        if 512<len(ids) and len(ids)+max_new<=model.max_context:
            item={"prompt":text,"rendered_prompt":rendered,"prompt_ids":ids,"prompt_tokens":len(ids),"runs":[]}
            report["prompt_benchmarks"].append(item)
            ref=case("long_chat/greedy",lambda:greedy(model,ids,stops,max_new,check))
            if ref:
                ref.update(mode=chosen,kind="greedy",repeat=0,response=tokenizer.decode(ref["generated_ids"],skip_special_tokens=True))
                item["runs"].append(ref);save()
                data=case("long_chat/mtp_k2",lambda:generate_window(model,ids,stops,max_new,check,2,"prefix"),prefix_ok)
                if data:
                    data.update(mode=chosen,kind="mtp_long_k2",repeat=0,response=tokenizer.decode(data["generated_ids"],skip_special_tokens=True),
                        same_as_greedy=same_output(ref,data),speedup_vs_greedy=ref["decode_seconds"]/data["decode_seconds"] if same_output(ref,data) and data["decode_seconds"]>0 else None)
                    item["runs"].append(data);save()
    rank=[]
    for depth,draft_mode in strategies:
        kind=f"mtp_{depth}_{draft_mode or 'same'}"
        runs=[r for item in report["prompt_benchmarks"] for r in item["runs"] if r["kind"]==kind]
        speeds=[r["speedup_vs_greedy"] for r in runs if r["speedup_vs_greedy"] is not None]
        exact=len(runs)==len(prompts)*reps and all(r["same_as_greedy"] for r in runs)
        rank.append({"strategy":kind,"runs":len(runs),"required_runs":len(prompts)*reps,"all_exact":exact,
            "eligible":exact and len(speeds)==len(runs),"median_speedup":statistics.median(speeds) if speeds else None,
            "median_decode_tps":statistics.median([r["decode_tokens_per_second"] or 0 for r in runs]) if runs else None})
    summary["mtp_ranking"]=sorted(rank,key=lambda x:(not x["eligible"],-(x["median_speedup"] or 0)))
    policy(model,chosen);case("selected_target_operation_profile",lambda:operation_profile(model,primary[:1],check))
    summary["counts"]={s:sum(c["status"]==s for c in cases) for s in ("passed","failed","skipped")}
    summary["complete"]=all(c["status"]=="passed" for c in cases)
    policy(model,"control");gc.collect();sync(model);guard();save()

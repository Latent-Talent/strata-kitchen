"""Matched multi-policy qualification under one native model owner.

Strata q4_spec.hpp accepted-prefix and refresh-row contract; local
request-owned GDN snapshots instead of upstream graph/device commit.
No persistent native pointers; no graph across native leases.
"""
from dataclasses import dataclass
from time import perf_counter
import gc
import logging
import statistics
import traceback
import torch
from .qwen4_model import RequestState
from .prompt_benchmark import fork_state,pick,SUITE,generate
from ..tokenizer import encode_chat

log=logging.getLogger(__name__)
PROFILES={
    "quick":{"prefill":(64,),"chunks":(0,16),"depths":(1,2),"policies":("fast_step","fast_window"),"repeats":1},
    "comprehensive":{"prefill":(64,128,256),"chunks":(0,16,64,128),"depths":(1,2,4,8),
        "policies":("fast_step","fast_window","group32","fused8","fused16","all_q81","gqa"),"repeats":2},
    "exhaustive":{"prefill":(32,64,128,256,384),"chunks":(0,8,16,32,64,128,256),"depths":(1,2,4,8),
        "policies":("fast_step","fast_window","group32","fused8","fused16","all_q81","gqa"),"repeats":3},
}
POLICIES={"fp32_step":("fp32","step","repeat"),"fp32_window":("fp32","window","repeat"),
          "fast_step":("fast","step","repeat"),"fast_window":("fast","window","repeat"),
          "group32":("group32","window","repeat"),"fused8":("fused8","window","repeat"),
          "fused16":("fused16","window","repeat"),"all_q81":("all_q81","window","repeat"),
          "gqa":("fast","window","gqa")}

class QualificationFailure(Exception):pass

def configure(model,name):
    model.mode,model.gdn_mode,model.attention_mode=POLICIES[name]
    model.dense_tile=1;model.fused_gdn=False;model.runtime_optimized=False;model.fused_hc=False;model.reuse_workspace=False;model.fast_routing=False
    model.strata_router=False;model.tensorcore_q8=False;model.replay_gdn=False;model.native_verify_moe=False;model.target_graphs=False;model.draft_graphs=False;model.bitplane_head=False;model.tensorcore_qsa=False

def sync(model):
    if model.compute_device.type=="cuda":torch.cuda.synchronize(model.compute_device)

def logits_ids(y):
    values,ids=y.max(-1)
    # Transfer once per window, not once per accepted token.
    result=torch.where(torch.isfinite(values),ids,-1).tolist()
    if any(i<0 for i in result):raise QualificationFailure("Nonfinite logits")
    return result

def begin_trace(state):
    if not state.valid or state.trace is not None:raise QualificationFailure("Invalid trace state")
    state.trace={"delta":{},"conv":{},"ple_conv":{}}
    return state.position,list(state.tokens)

def commit_prefix(state,start,window,keep,history_size,reuse_kv=False,device_keep=None):
    position,tokens=start;n=len(window)
    if not 1<=keep<=n or state.position!=position+n or state.trace is None:
        raise QualificationFailure("Invalid prefix commit geometry")
    trace=state.trace
    replay=trace.get("gdn_replay")
    if replay is not None:
        if set(replay)!=set(state.delta):raise QualificationFailure("Missing recurrent replay inputs")
        if not trace.get("gdn_committed",False):
            if device_keep is None:
                device_keep=torch.tensor(keep,device=next(iter(state.delta.values())).device,dtype=torch.long)
            for i,(k,v,gate,beta) in replay.items():
                torch.ops.strata_kitchen.gdn_commit_dev(state.delta[i],k,v,gate,beta,device_keep,state.gdn_transposed)
    if keep<n:
        if replay is None:
            if set(trace["delta"])!=set(state.delta):
                raise QualificationFailure("Missing recurrent prefix snapshots")
            for i,values in trace["delta"].items():state.delta[i].copy_(values[keep-1])
        for kind in ("conv","ple_conv"):
            dst=getattr(state,kind)
            if set(trace[kind])!=set(dst):raise QualificationFailure("Missing convolution prefix snapshots")
            for i,(p,hist) in trace[kind].items():dst[i]=p[keep:keep+hist].clone()
        rejected=n-keep
        from .qsa import trim_index
        for i,cache in state.index.items():
            state.index[i]=trim_index(cache,len(cache[0])-rejected)
        for i,(k,v) in state.kv.items():
            # KV is replace-only: subsequent append uses torch.cat, never
            # writes into old storage. A bounded prefix view is safe here.
            if i in state.kv_pools:
                state.kv[i]=state.kv_pools[i].trim(len(k)-rejected)
            else:state.kv[i]=(k[:-rejected],v[:-rejected]) if reuse_kv else (k[:-rejected].contiguous().clone(),v[:-rejected].contiguous().clone())
    state.position=position+keep
    state.tokens=(tokens+list(window[:keep]))[-history_size:]
    state.trace=None

def adaptive_depth(previous):
    if not previous:return 2
    last=previous[-3:]
    if any(r["kept"]==1 for r in last[-2:]):return 1
    tried=sum(len(r["proposals"]) for r in last)
    kept=sum(r["kept"]-1 for r in last)
    if tried and kept==tried and len(last)>=2:return min(8,max(2,2*len(last[-1]["proposals"])))
    if tried and kept/tried>=0.75:return 4
    return 2

def adaptive_cost_depth(previous):
    """Use accepted-prefix history, including rejected work, to choose width.

    Unlike the old rule, a single rejection does not lock the next two
    rounds to K1. Estimate relative draft/verify costs from measured rounds.
    """
    if not previous:return 4
    last=previous[-8:]
    # Per-position survival counts with a weak prior. Count only observed
    # verification positions, not unexamined suffixes after rejection.
    survival=[]
    for j in range(8):
        observed=[r for r in last if len(r['proposals'])>j and r['kept']>=j+1]
        accepted=sum(r['kept']>j+1 for r in observed)
        survival.append((accepted+1.5)/(len(observed)+2.0))
    draft_cost=statistics.median([r['draft_ms']/max(1,len(r['proposals'])) for r in last])
    verify_cost=statistics.median([r['verify_ms'] for r in last])
    best=1;best_rate=-1
    for k in (1,2,4,8):
        chance=1.;expected=1.
        for p in survival[:k]:
            chance*=p;expected+=chance
        rate=expected/max(1e-6,verify_cost+draft_cost*k)
        if rate>best_rate:best,best_rate=k,rate
    return best

def prefill_sequence(model,ids,state,check,chunk=256,retain_hidden=True):
    chunks=[];y=None;h=None
    cap=min(chunk,model.max_batch)
    for lo in range(0,len(ids),cap):
        y,h=model(ids[lo:lo+cap],state,check,skip_logits=(lo+cap<len(ids)))
        if retain_hidden:chunks.append(h)
    return y,torch.cat(chunks,0) if retain_hidden else h

def generate_window(model,ids,stops,max_new,check,depth=1,commit="prefix",draft_mode=None,prefill_chunk=512,*,on_tokens=None):
    """Emit immutable deltas of confirmed IDs only. Callback errors abort generation."""
    if depth not in (1,2,4,6,8,"adaptive","cost") or commit not in ("prefix","replay"):raise ValueError("Invalid speculative strategy")
    if len(ids)<2 or max_new<1 or len(ids)+max_new>model.max_context:raise ValueError("Prompt exceeds bounded context")
    if commit=="prefix" and model.gdn_mode!="window":raise ValueError("Prefix commit requires window GDN")
    target=RequestState();draft=RequestState(position=1)
    sync(model);begin=perf_counter()
    y,h=prefill_sequence(model,ids,target,check,prefill_chunk);sync(model)
    prefill=perf_counter()-begin;first=pick(y)
    ttft=perf_counter()-begin
    result={"rounds":[],"draft_tried":0,"draft_accepted":0,"target_calls":0,"target_token_rows":0,"draft_seed_seconds":0.0,"decode_segments":[]}
    target_mode=model.mode
    optimized=getattr(model,"runtime_optimized",False)
    def draft_call(*args,seed=False):
        model.mode=draft_mode or target_mode
        try:
            if seed and optimized and hasattr(model,"seed_draft"):
                return model.seed_draft(*args)
            return model.draft(*args)
        finally:model.mode=target_mode
    generated=[];stop=None
    graph=None
    graph_runs=0;graph_captures=0
    draft_graph=None;draft_graph_runs=0;draft_graph_captures=0
    draft_refresh_runs=0;draft_refresh_captures=0
    dense_cap=min(model.qsa_budget,((len(ids)+max_new+8+127)//128)*128) if len(ids)+max_new+8<=model.qsa_budget else 0
    if first not in stops and on_tokens is not None:
        on_tokens((first,))
    if first in stops:stop=first
    elif max_new==1:generated.append(first)
    else:
        start=perf_counter()
        cap=min(prefill_chunk,model.max_batch)
        for lo in range(0,len(ids)-1,cap):draft_call(ids[1+lo:1+lo+cap],h[:-1][lo:lo+cap],draft,check,seed=True)
        sync(model)
        result["draft_seed_seconds"]=perf_counter()-start
        token=first;prev=h[-1:].contiguous();pending_tokens=[];pending_hidden=[]
        segment_start=perf_counter();segment_tokens=0;segment_tried=0;segment_accepted=0
        try:
            while len(generated)<max_new:
                check()
                if token in stops:stop=token;break
                generated.append(token)
                if on_tokens is not None and len(generated)>1:
                    on_tokens((token,))
                if len(generated)>=max_new:break
                start=perf_counter()
                dt=pending_tokens+[token]
                dh=torch.cat(pending_hidden+[prev],0) if pending_hidden else prev
                if draft.position!=target.position-len(pending_tokens):raise QualificationFailure("Draft cache misalignment")
                # Captured refresh consumes the true accepted prefix and anchor.
                # Decide before eager refresh so no duplicate cache writes occur.
                proposals=[]
                requested=adaptive_depth(result["rounds"]) if depth=="adaptive" else adaptive_cost_depth(result["rounds"]) if depth=="cost" else depth
                n=min(requested,max_new-len(generated),model.max_context-target.position-1)
                graph_draft=(getattr(model,"draft_graphs",False) and depth in (4,6,8) and n==depth
                    and draft_mode in (None,target_mode) and (dense_cap or draft.position>=model.qsa_budget+5)
                    and draft.position+len(dt)+depth<=min(model.max_context,dense_cap or model.max_context) and model.n in draft.kv_pools
                    and not draft.kv_pools[model.n].shared and not draft.kv_pools[model.n].borrowed_tail)
                if draft_graph is not None and not graph_draft:
                    draft_graph_runs+=draft_graph.runs;draft_graph_captures+=draft_graph.captures
                    draft_refresh_runs+=draft_graph.refresh_runs;draft_refresh_captures+=draft_graph.refresh_captures
                    draft_graph.close();draft_graph=None
                if graph_draft:
                    if draft_graph is None:
                        from .draft_graph import DraftGraph
                        draft_graph=DraftGraph(model,draft,dense_cap=dense_cap,screen=graph.screen if graph is not None else None,depth=depth)
                        draft_graph.__enter__()
                    proposals=draft_graph.refresh_and_chain(dt,dh)
                    # Speculative steps beyond the first EOS are discarded,
                    # exactly like the eager chain.
                    for j,p in enumerate(proposals):
                        if p in stops:proposals=proposals[:j+1];break
                else:
                    dy,dh=draft_call(dt,dh,draft,check)
                    proposed=pick(dy)
                    chain=fork_state(draft,borrow_tail=getattr(model,"replay_gdn",False)) if not optimized or (n>1 and proposed not in stops) else None
                    chain_hidden=dh[-1:].contiguous() if chain is not None else None
                    for j in range(n):
                        proposals.append(proposed)
                        if proposed in stops or j+1==n:break
                        dy,hh=draft_call([proposed],chain_hidden,chain,check)
                        chain_hidden=hh[-1:].contiguous();proposed=pick(dy)
                    del chain,chain_hidden,dy
                del dh
                after_draft=perf_counter()
                window=[token]+proposals
                use_graph=(getattr(model,"target_graphs",False) and commit=="prefix" and depth in (4,6,8)
                           and len(window)==depth+1 and (dense_cap or target.position>=model.qsa_budget+4)
                           and target.position+2*depth<=min(model.max_context,dense_cap or model.max_context))
                if graph is not None and not use_graph:
                    graph_runs+=graph.runs;graph_captures+=graph.captures
                    graph.close();graph=None
                if use_graph:
                    if graph is None:
                        from .graph_runtime import TargetGraphs
                        graph=TargetGraphs(model,target,depth+1,dense_cap=dense_cap,screen=draft_graph.screen if draft_graph is not None else None,embedding_table=draft_graph.table if draft_graph is not None else None)
                        graph.__enter__()
                    argmax,graph_keep,vh=graph.run(window)
                    saved=vy=None
                else:
                    if commit=="prefix":saved=begin_trace(target)
                    else:saved=fork_state(target)
                    vy,vh=model(window,target,check,all_logits=True)
                device_keep=None
                if not use_graph and commit=="prefix" and getattr(model,"replay_gdn",False):
                    # Strata spec_accept: count the matching leading draft IDs.
                    # Commit recurrent state on-device before the sole readback.
                    values,indices=vy.max(-1)
                    indices=torch.where(torch.isfinite(values),indices,-1)
                    expected=torch.tensor(proposals,device=vy.device,dtype=torch.long)
                    device_keep=(indices[:-1]==expected).long().cumprod(0).sum()+1
                    for i,(k,v,gate,beta) in target.trace.get("gdn_replay",{}).items():
                        torch.ops.strata_kitchen.gdn_commit_dev(target.delta[i],k,v,gate,beta,device_keep,target.gdn_transposed)
                    target.trace["gdn_committed"]=True
                    packed=torch.cat((device_keep.reshape(1),indices)).tolist()
                    if any(j<0 for j in packed[1:]):raise QualificationFailure("Nonfinite logits")
                    argmax=packed[1:]
                elif not use_graph:argmax=logits_ids(vy)
                result["target_calls"]+=1;result["target_token_rows"]+=len(window)
                after_verify=perf_counter()
                keep=1
                for j,p in enumerate(proposals):
                    result["draft_tried"]+=1
                    if argmax[j]!=p:break
                    result["draft_accepted"]+=1;keep+=1
                    if p in stops:break
                if use_graph:
                    if keep!=graph_keep:raise QualificationFailure("Device/host accepted count mismatch")
                    next_token=argmax[keep-1]
                elif commit=="prefix":
                    commit_prefix(target,saved,window,keep,model.ple_hash.ngram-1,reuse_kv=optimized,device_keep=device_keep)
                    next_token=argmax[keep-1]
                elif keep<len(window):
                    target=saved
                    y,vh=model(window[:keep],target,check,all_logits=True)
                    next_token=pick(y)
                    result["target_calls"]+=1;result["target_token_rows"]+=keep
                else:next_token=argmax[keep-1]
                pending_tokens=[];pending_hidden=[]
                for j in range(1,keep):
                    p=window[j]
                    if p in stops:stop=p;break
                    generated.append(p)
                    pending_tokens.append(p);pending_hidden.append(vh[j-1:j].contiguous())
                prev=vh[keep-1:keep].contiguous();token=next_token
                # Commit copies are ordered on the same stream. The next token
                # selection waits for them naturally; avoid a device-wide fence.
                if not getattr(model,"reuse_workspace",False):sync(model)
                result["rounds"].append({"proposals":proposals,"target_predictions":argmax[:len(proposals)],
                    "kept":keep,"requested_depth":requested,"draft_ms":(after_draft-start)*1000,"verify_ms":(after_verify-after_draft)*1000,
                    "commit_ms":(perf_counter()-after_verify)*1000,"wall_ms":(perf_counter()-start)*1000})
                del saved,vy,vh
                if on_tokens is not None and pending_tokens:
                    on_tokens(tuple(pending_tokens))
                if len(generated)-segment_tokens>=128:
                    sync(model);now=perf_counter()
                    result["decode_segments"].append({"generated":len(generated),"tokens":len(generated)-segment_tokens,"seconds":now-segment_start,"tokens_per_second":(len(generated)-segment_tokens)/max(now-segment_start,1e-9),"draft_tried":result["draft_tried"]-segment_tried,"draft_accepted":result["draft_accepted"]-segment_accepted})
                    segment_start=now;segment_tokens=len(generated);segment_tried=result["draft_tried"];segment_accepted=result["draft_accepted"]
                if stop is not None:break
        finally:
            try:
                if draft_graph is not None:
                    draft_graph_runs+=draft_graph.runs;draft_graph_captures+=draft_graph.captures
                    draft_refresh_runs+=draft_graph.refresh_runs;draft_refresh_captures+=draft_graph.refresh_captures
                    draft_graph.close()
            finally:
                if graph is not None:
                    graph_runs+=graph.runs;graph_captures+=graph.captures
                    graph.close()
    result.update(graph_rounds=graph_runs,graph_captures=graph_captures,draft_graph_rounds=draft_graph_runs,draft_graph_captures=draft_graph_captures,draft_refresh_rounds=draft_refresh_runs,draft_refresh_captures=draft_refresh_captures)
    sync(model);elapsed=perf_counter()-begin;dec=max(0.,elapsed-ttft)
    result.update(generated_ids=generated,stop_id=stop,prefill_seconds=prefill,ttft_seconds=ttft,
        decode_seconds=dec,total_seconds=elapsed,prefill_tokens_per_second=len(ids)/max(prefill,1e-9),
        decode_tokens_per_second=(len(generated)-1)/dec if len(generated)>1 and dec>0 else None)
    return result

def same_output(a,b):
    return a["generated_ids"]==b["generated_ids"] and a["stop_id"]==b["stop_id"]

def parity(a,b):
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise QualificationFailure("Nonfinite parity tensors")
    d=((a-b).abs().amax(-1)/b.abs().amax(-1).clamp_min(1e-6)).max().item()
    return {"normalized_max_error":d,"argmax_equal":bool(torch.equal(a.argmax(-1),b.argmax(-1)))}

def prefix_gate(model,ids,check):
    """Force partial acceptance independent of actual drafter luck."""
    configure(model,"fp32_window")
    prefix=ids[:min(8,len(ids)-4)]
    win=ids[len(prefix):len(prefix)+4]
    if len(prefix)<2 or len(win)!=4:raise ValueError("Need at least six prompt tokens")
    state=RequestState()
    model(prefix,state,check)
    results=[]
    for keep in (1,2,3,4):
        a=fork_state(state);b=fork_state(state)
        start=begin_trace(a)
        model(win,a,check,all_logits=True)
        commit_prefix(a,start,win,keep,model.ple_hash.ngram-1)
        model(win[:keep],b,check)
        if a.position!=b.position or a.tokens!=b.tokens:raise QualificationFailure("Prefix metadata parity failed")
        # Independent continuation exercises all committed state.
        ya,ha=model([ids[-1]],a,check);yb,hb=model([ids[-1]],b,check)
        err=parity(ya,yb);hidden=parity(ha.flatten(1),hb.flatten(1))
        if err["normalized_max_error"]>0.005 or hidden["normalized_max_error"]>0.005 or not err["argmax_equal"]:
            raise QualificationFailure("Forced prefix commit parity failed")
        results.append({"kept":keep,"logits":err,"hidden":hidden})
    return results

def gdn_gate(model,check):
    """New register-window op vs qualified repeated step, both layouts/pairings."""
    dev=model.compute_device;rows=[]
    for grouped in (False,True):
        for major in (False,True):
            for n in (1,4,9,64):
                check();hk,hv=4,8
                rng=torch.Generator(device=dev).manual_seed(93+n)
                rand=lambda *shape:torch.randn(*shape,device=dev,generator=rng)*0.05
                s=rand(*((hv,128,128) if major else (128,hv,128)))
                q,k=rand(n,hk,128),rand(n,hk,128);v=rand(n,hv,128)
                g=-rand(n,hv).abs();beta=rand(n,hv).sigmoid()
                a=s.clone();b=s.clone();out=torch.empty_like(v);ref=torch.empty_like(v)
                tr=s.new_empty((n-1 if n<=9 else 0,*s.shape));refs=[]
                for j in range(n):
                    torch.ops.strata_kitchen.gdn_step_out(a,q[j],k[j],v[j],g[j],beta[j],ref[j],grouped,major)
                    if j+1<n and n<=9:refs.append(a.clone())
                torch.ops.strata_kitchen.gdn_window_out(b,q,k,v,g,beta,out,tr,grouped,major)
                torch.testing.assert_close(b,a,atol=2e-6,rtol=2e-5)
                torch.testing.assert_close(out,ref,atol=2e-6,rtol=2e-5)
                if refs:torch.testing.assert_close(tr,torch.stack(refs),atol=2e-6,rtol=2e-5)
                max_error=(out-ref).abs().max().item()
                samples={}
                for method in ("step","window"):
                    ev1,ev2=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    ev1.record()
                    for _ in range(10):
                        if method=="step":
                            for j in range(n):torch.ops.strata_kitchen.gdn_step_out(a,q[j],k[j],v[j],g[j],beta[j],ref[j],grouped,major)
                        else:torch.ops.strata_kitchen.gdn_window_out(b,q,k,v,g,beta,out,tr[:0],grouped,major)
                    ev2.record();ev2.synchronize();samples[method]=ev1.elapsed_time(ev2)*100
                rows.append({"tokens":n,"grouped":grouped,"head_major":major,"timing_us":samples,
                             "max_out_error":max_error})
    return rows

def prefill_case(model,ids,chunk,check,profile=False):
    state=RequestState();device=model.compute_device;sync(model)
    events=[];last=None;start=perf_counter()
    if profile:
        e=torch.cuda.Event(enable_timing=True);e.record();events.append(("start",e))
    def layer(i,h):
        e=torch.cuda.Event(enable_timing=True);e.record();events.append((str(i),e))
    for lo in range(0,len(ids),chunk or len(ids)):
        subset=ids[lo:lo+(chunk or len(ids))]
        last,_=model(subset,state,check,on_layer=layer if profile else None)
    if profile:
        e=torch.cuda.Event(enable_timing=True);e.record();events.append(("end",e))
    enqueue=perf_counter()-start;sync(model);elapsed=perf_counter()-start
    data={"seconds":elapsed,"tokens_per_second":len(ids)/elapsed,"host_enqueue_seconds":enqueue}
    if profile:data["layer_event_ms"]=[{"from":a[0],"to":b[0],"ms":a[1].elapsed_time(b[1])} for a,b in zip(events,events[1:])]
    return last.cpu(),data


def operation_profile(model,ids,check):
    events=[]
    sync(model)
    start=perf_counter()
    def mark(label):
        ev=torch.cuda.Event(enable_timing=True);ev.record()
        events.append((label,ev,perf_counter()-start))
    model.profile_callback=mark
    try:
        mark("start")
        y,_=model(ids,RequestState(),check)
        mark("end");sync(model)
    finally:model.profile_callback=None
    elapsed=perf_counter()-start
    totals={};rows=[]
    for a,b in zip(events,events[1:]):
        name=b[0];ms=a[1].elapsed_time(b[1])
        row={"from":a[0],"to":name,"event_ms":ms,"host_ms":(b[2]-a[2])*1000}
        rows.append(row);totals[name]=totals.get(name,0.)+ms
    return {"tokens":len(ids),"elapsed_seconds":elapsed,"total_event_ms_by_end_marker":totals,
            "intervals":rows,"scope":"CUDA stream event intervals include launch gaps and possible host stalls, not exclusive kernel time"}

def gdn_graph_probe(model,check):
    """Graph only ordinary Torch-owned tensors; never capture AIMDO leases."""
    dev=model.compute_device;n=8;hk=4;hv=8
    rng=torch.Generator(device=dev).manual_seed(541)
    rand=lambda *shape:torch.randn(*shape,device=dev,generator=rng)*0.05
    init=rand(128,hv,128);state=init.clone();q,k=rand(n,hk,128),rand(n,hk,128)
    v=rand(n,hv,128);g=-rand(n,hv).abs();beta=rand(n,hv).sigmoid()
    out=torch.empty_like(v);trace=state.new_empty((0,*state.shape))
    def launch():
        state.copy_(init)
        torch.ops.strata_kitchen.gdn_window_out(state,q,k,v,g,beta,out,trace,False,False)
    launch();sync(model);expected=out.clone();expected_state=state.clone()
    stream=torch.cuda.Stream(device=dev);graph=torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        for _ in range(3):launch()
    torch.cuda.current_stream(dev).wait_stream(stream)
    try:
        with torch.cuda.graph(graph,stream=stream):launch()
        graph.replay();sync(model)
        torch.testing.assert_close(out,expected,atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(state,expected_state,atol=2e-6,rtol=2e-5)
        samples={}
        for name,fn in (("eager",launch),("graph",graph.replay)):
            check();a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start=perf_counter();a.record()
            for _ in range(100):fn()
            b.record();b.synchronize()
            samples[name]={"stream_us":a.elapsed_time(b)*10,"wall_us":(perf_counter()-start)*10000}
        return {"tokens":n,"timings":samples,"scope":"standalone GDN plus state reset, not full-model graph"}
    finally:
        sync(model);graph.reset()

def run_autonomous(model,tokenizer,stops,prompt,max_new,run_suite,repeats,include_fast,temperature,
                   check,save,report,snapshot,profile="comprehensive",guard=lambda:None):
    if profile not in PROFILES or not 1<=max_new<=256 or not 0<=temperature<=2:raise ValueError("Invalid suite settings")
    cfg=PROFILES[profile];reps=min(repeats,cfg["repeats"]);suite=[]
    report["autonomous"]={"profile":profile,"effective_repeats":reps,"cases":suite,
        "deferred":["long-context sparse QSA","persistent CUDA graphs over AIMDO leases","independent engine logit oracle","non-greedy speculative sampling"],
        "ranking_scope":"same prompt, exact generated token and stop parity against matched greedy baseline; no extrapolated throughput"}
    report["prompt_benchmarks"]=[]
    def case(name,fn,requires=True):
        check();rec={"name":name,"status":"running"};suite.append(rec);save()
        if not requires:rec.update(status="skipped",reason="Prerequisite failed");save();return None
        log.warning("Strata suite case %s: %s",len(suite),name)
        start=perf_counter()
        torch.cuda.reset_peak_memory_stats(model.compute_device)
        try:
            result=fn();sync(model);guard()
            rec.update(status="passed",result=result)
        except (QualificationFailure,AssertionError,ValueError) as exc:
            sync(model);guard()
            rec.update(status="failed",error=str(exc),traceback=traceback.format_exc())
            result=None
        # Arbitrary RuntimeError, CUDA failures, interruptions and lease
        # failures are intentionally fatal; do not continue a poisoned run.
        except BaseException as exc:
            rec.update(status="fatal",error=str(exc))
            raise
        finally:
            rec["seconds"]=perf_counter()-start
            rec["peak_torch_allocated_bytes"]=int(torch.cuda.max_memory_allocated(model.compute_device))
            rec["peak_torch_reserved_bytes"]=int(torch.cuda.max_memory_reserved(model.compute_device))
            rec["residency"]=snapshot();save()
        return result
    texts=[prompt.strip()]
    if not texts[0]:raise ValueError("Empty prompt")
    if run_suite and profile!="quick":texts.extend(SUITE)
    prompts=[]
    for text in texts:
        rendered,ids=encode_chat(tokenizer,text)
        if len(ids)+max_new>model.max_context:raise ValueError("Prompt + output exceeds short-context limit")
        prompts.append((text,rendered,ids))
    primary=prompts[0][2]
    gdn_ok=case("gdn_window_16_configurations",lambda:gdn_gate(model,check)) is not None
    # Force every partial prefix independent of real MTP acceptance.
    prefix_ok=case("forced_prefix_commit",lambda:prefix_gate(model,primary,check),gdn_ok) is not None
    if profile!="quick":case("standalone_gdn_graph",lambda:gdn_graph_probe(model,check),gdn_ok)
    policies=["fp32_step"]+list(cfg["policies"] if include_fast else ())
    if not gdn_ok:policies=[p for p in policies if POLICIES[p][1]=="step"]
    # Chunk sweep on repeated tokenized natural-language text. Exact
    # length requested, no pretending it is a new independent chat prompt.
    body=tokenizer.encode("The sky appears blue because air molecules scatter short wavelengths of sunlight. ",add_special_tokens=False)
    for n in cfg["prefill"]:
        if n>model.max_context or not body:continue
        ids=(body*((n+len(body)-1)//len(body)))[:n]
        configure(model,"fp32_step")
        ref,_=prefill_case(model,ids,0,check)
        for pol in ("fp32_step","fp32_window","fast_step","fast_window") if include_fast else ("fp32_step","fp32_window"):
            if POLICIES[pol][1]=="window" and not gdn_ok:continue
            configure(model,pol)
            for chunk in cfg["chunks"]:
                if chunk>=n:continue
                def run():
                    samples=[];errors=[]
                    for _ in range(reps):
                        y,t=prefill_case(model,ids,chunk,check);samples.append(t);errors.append(parity(y,ref))
                    if pol.startswith("fp32") and any(e["normalized_max_error"]>0.005 or not e["argmax_equal"] for e in errors):raise QualificationFailure("FP32 prefill parity failed")
                    return {"policy":pol,"tokens":n,"chunk":chunk or n,"samples":samples,"parity":errors}
                case(f"prefill/{pol}/{n}/chunk{chunk or n}",run)
    configure(model,"fast_window" if include_fast and gdn_ok else "fp32_step")
    case("layer_event_profile",lambda:prefill_case(model,primary,0,check,profile=True)[1])
    if profile!="quick":
        for n in (1,min(64,model.max_context)):
            ids=(primary*((n+len(primary)-1)//len(primary)))[:n]
            case(f"operation_event_profile/{n}",lambda:operation_profile(model,ids,check))
    # Screen all execution policies on same primary prompt; strict
    # ranking requires matching the fp32 greedy token sequence.
    baseline=None;policy_results={}
    for pol in policies:
        configure(model,pol)
        def screen():
            samples=[generate(model,primary,stops,max_new,check) for _ in range(reps)]
            return {"samples":samples,"rate":statistics.median([s["decode_tokens_per_second"] or 0. for s in samples]),
                    "repeat_equal":all(same_output(samples[0],s) for s in samples)}
        data=case("policy/"+pol,screen)
        if data is None:continue
        if pol=="fp32_step":baseline=data["samples"][0]
        data["same_as_fp32"]=baseline is not None and all(same_output(baseline,s) for s in data["samples"])
        policy_results[pol]=data;save()
    ranked=sorted(({"policy":p,"median_decode_tps":v["rate"]} for p,v in policy_results.items() if v["same_as_fp32"] and v["repeat_equal"]),key=lambda x:-x["median_decode_tps"])
    report["autonomous"]["policy_ranking"]=ranked
    chosen=ranked[0]["policy"] if ranked else "fp32_step"
    # Use window version for prefix strategy even when step is faster;
    # compare to its own matched greedy run, never the faster unrelated policy.
    spec_policy=chosen
    if POLICIES[chosen][1]!="window" and gdn_ok:spec_policy="fp32_window" if chosen=="fp32_step" else "fast_window"
    if not include_fast and gdn_ok:spec_policy="fp32_window"
    report["autonomous"]["spec_policy"]=spec_policy;save()
    for idx,(text,rendered,ids) in enumerate(prompts):
        configure(model,spec_policy)
        item={"prompt":text,"rendered_prompt":rendered,"prompt_ids":ids,"prompt_tokens":len(ids),"runs":[]}
        report["prompt_benchmarks"].append(item);save()
        for rep in range(reps):
            def greedy():return generate(model,ids,stops,max_new,check)
            ref=case(f"prompt{idx}/greedy/r{rep}",greedy)
            if ref is None:continue
            def add(data,kind):
                data.update(mode=spec_policy,kind=kind,repeat=rep,response=tokenizer.decode(data["generated_ids"],skip_special_tokens=True))
                data["acceptance"]=data["draft_accepted"]/data["draft_tried"] if data["draft_tried"] else None
                item["runs"].append(data);save()
                log.warning("Strata %s %s: %.2f t/s: %s",idx+1,kind,data["decode_tokens_per_second"] or 0,data["response"])
            add(ref,"greedy")
            strategies=[(k,"prefix") for k in cfg["depths"]]+[(1,"replay")]
            if profile=="exhaustive":strategies.extend((k,"replay") for k in (2,4,8))
            if rep%2:strategies.reverse()
            for depth,commit in strategies:
                kind=f"mtp_k{depth}_{commit}"
                data=case(f"prompt{idx}/{kind}/r{rep}",lambda:generate_window(model,ids,stops,max_new,check,depth,commit),
                    requires=prefix_ok if commit=="prefix" else True)
                if data is None:continue
                data["same_as_greedy"]=same_output(ref,data)
                data["speedup_vs_greedy"]=ref["decode_seconds"]/data["decode_seconds"] if data["same_as_greedy"] and data["decode_seconds"]>0 else None
                add(data,kind)
        if temperature>0:
            data=case(f"prompt{idx}/sampled",lambda:generate(model,ids,stops,max_new,check,temperature=temperature))
            if data is not None:add(data,"sampled")
    # Require every prompt/repeat to qualify before ranking a strategy.
    ranking=[]
    for kind in sorted({r["kind"] for item in report["prompt_benchmarks"] for r in item["runs"] if r["kind"].startswith("mtp_")}):
        runs=[r for item in report["prompt_benchmarks"] for r in item["runs"] if r["kind"]==kind]
        exact=all(r["same_as_greedy"] for r in runs)
        speeds=[r["speedup_vs_greedy"] for r in runs if r["speedup_vs_greedy"] is not None]
        ranking.append({"strategy":kind,"runs":len(runs),"required_runs":len(prompts)*reps,"all_exact":exact,
            "eligible":exact and len(runs)==len(prompts)*reps and len(speeds)==len(runs),
            "median_speedup":statistics.median(speeds) if speeds else None})
    report["autonomous"]["mtp_ranking"]=sorted(ranking,key=lambda x:(not x["eligible"],-(x["median_speedup"] or 0)))
    report["autonomous"]["counts"]={s:sum(c["status"]==s for c in suite) for s in ("passed","failed","skipped")}
    report["autonomous"]["complete"]=all(c["status"]=="passed" for c in suite)
    configure(model,"fp32_step");gc.collect();sync(model);guard();save()

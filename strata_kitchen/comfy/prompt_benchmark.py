"""Text generation benchmark with request-local greedy speculative verification.

Strata q4lite/q4_spec.hpp: accept leading draft tokens, commit only the kept
prefix, refresh drafter from true target hidden. Here K=1 with a conservative
delta-state snapshot/replay; no graphs or persistent pointers.
"""
import logging
import statistics
from time import perf_counter
import torch
from .qwen4_model import RequestState
from ..tokenizer import encode_chat

log=logging.getLogger(__name__)
DEFAULT_PROMPT="Explain why the sky is blue in three short sentences."
SUITE=("What is 17 multiplied by 23? Give the answer and one line of working.",
       "Write a Python function that returns the largest number in a list.")

def fork_state(state,borrow_tail=False):
    # GDN mutates delta in place; conv, PLE history and KV append replace
    # tensors, never mutate prior values in the currently qualified model.
    if not state.valid:raise RuntimeError("Cannot snapshot invalid request")
    return RequestState(position=state.position,tokens=list(state.tokens),
        conv=dict(state.conv),delta={i:v.clone() for i,v in state.delta.items()},gdn_transposed=state.gdn_transposed,
        kv=dict(state.kv),ple_conv=dict(state.ple_conv),index=dict(state.index),kv_pools={i:(p.fork_tail() if borrow_tail else p.fork()) for i,p in state.kv_pools.items()},valid=True)

def pick(y):
    # Reject nonfinite maxima before selecting the token.
    v,i=y[-1].max(-1)
    token=int(torch.where(torch.isfinite(v),i,-1))
    if token<0:raise RuntimeError("Nonfinite maximum logit")
    return token

def generate(model,ids,stops,max_new,check,speculative=False,temperature=0.0,seed=42):
    if len(ids)<2 or max_new<1 or len(ids)+max_new>model.max_context:
        raise ValueError(f"Prompt ({len(ids)}) + requested output ({max_new}) exceeds short-context capacity {model.max_context}, or prompt too short")
    if speculative and temperature!=0:raise ValueError("Greedy verification only")
    dev=model.compute_device
    target=RequestState()
    torch.cuda.synchronize(dev)
    begin=perf_counter()
    y,h=model(ids,target,check)
    torch.cuda.synchronize(dev)
    prefill=perf_counter()-begin
    gen=torch.Generator(device=dev).manual_seed(seed)
    def select(logits):
        if temperature==0:return pick(logits)
        probs=(logits[-1]/temperature).softmax(-1)
        return int(torch.multinomial(probs,1,generator=gen))
    first=select(y)
    ttft=perf_counter()-begin
    if first in stops:
        return {"generated_ids":[],"stop_id":first,"prefill_seconds":prefill,"ttft_seconds":ttft,
                "decode_seconds":0.0,"decode_tokens_per_second":None,"total_seconds":ttft,
                "prefill_tokens_per_second":len(ids)/prefill,"rounds":[],"draft_tried":0,"draft_accepted":0,
                "draft_seed_seconds":0.0,"target_calls":0,"target_token_rows":0}
    draft=None;prev=h[-1:].contiguous();pending=None
    draft_seed=0.0
    if speculative:
        start=perf_counter();draft=RequestState(position=1)
        dy,dh=model.draft(ids[1:],h[:-1],draft,check)
        del dy,dh
        torch.cuda.synchronize(dev);draft_seed=perf_counter()-start
    generated=[];rounds=[];stop=None;tried=accepted=calls=rows=0
    token=first
    while len(generated)<max_new:
        check()
        if token in stops:stop=token;break
        generated.append(token)
        if len(generated)==max_new:break
        start=perf_counter()
        if not speculative:
            y,h=model([token],target,check)
            calls+=1;rows+=1
            token=select(y)
            rounds.append({"kept":1,"wall_ms":(perf_counter()-start)*1000})
            continue
        # Refresh previously accepted draft row using its *true* preceding
        # target hidden, in the same call as the current guaranteed token.
        if pending is None:
            dt=[token];dh=prev
        else:
            old_token,old_hidden=pending
            dt=[old_token,token];dh=torch.cat((old_hidden,prev),0)
        if draft.position!=target.position-len(dt)+1:
            raise RuntimeError("Target/drafter cache position mismatch")
        dy,_=model.draft(dt,dh,draft,check)
        proposed=pick(dy)
        after_draft=perf_counter()
        saved=fork_state(target)
        # A width-2 target call computes the next prediction for both rows.
        vy,vh=model([token,proposed],target,check,all_logits=True)
        correct=pick(vy[:1]);tried+=1;calls+=1;rows+=2
        after_verify=perf_counter()
        ok=correct==proposed
        if ok:
            accepted+=1
            if proposed in stops:
                stop=proposed
            else:
                generated.append(proposed)
                pending=(proposed,vh[:1].contiguous())
                prev=vh[1:].contiguous()
                token=pick(vy[1:])
        else:
            # Restore every recurrent state and cache dictionary before
            # replaying only the guaranteed row. Never keep rejected KV.
            target=saved
            y,h=model([token],target,check)
            calls+=1;rows+=1
            prev=h[-1:].contiguous();pending=None
            token=pick(y)
        del saved,vy,vh,dy,dh
        rounds.append({"kept":2 if ok else 1,"draft":proposed,"target":correct,
                       "accepted":ok,"draft_ms":(after_draft-start)*1000,
                       "snapshot_verify_ms":(after_verify-after_draft)*1000,
                       "rollback_ms":0.0 if ok else (perf_counter()-after_verify)*1000,
                       "wall_ms":(perf_counter()-start)*1000})
        if stop is not None:break
    torch.cuda.synchronize(dev)
    elapsed=perf_counter()-begin
    decode=max(0.,elapsed-ttft)
    return {"generated_ids":generated,"stop_id":stop,"prefill_seconds":prefill,"ttft_seconds":ttft,
            "decode_seconds":decode,"decode_tokens_per_second":(len(generated)-1)/decode if len(generated)>1 and decode>0 else None,
            "total_seconds":elapsed,"prefill_tokens_per_second":len(ids)/prefill,
            "rounds":rounds,"draft_tried":tried,"draft_accepted":accepted,
            "draft_seed_seconds":draft_seed,"target_calls":calls,"target_token_rows":rows}

def run_prompts(model,tokenizer,stops,prompt,max_new,run_suite,repeats,include_fast,temperature,check,save,report,snapshot):
    if not 1<=max_new<=256 or not 0.0<=temperature<=2.0:
        raise ValueError("Invalid generation settings")
    prompts=[prompt.strip()]
    if not prompts[0]:raise ValueError("Prompt must not be empty")
    if run_suite:prompts.extend(SUITE)
    modes=["fp32"]+(["fast"] if include_fast else [])
    report["prompt_benchmarks"]=[]
    report["prompt_settings"]={"max_new_tokens":max_new,"suite":run_suite,"repeats":min(2,repeats),
                              "temperature":temperature,"mtp_temperature":0.0,"context_limit":model.max_context}
    for index,text in enumerate(prompts):
        rendered,ids=encode_chat(tokenizer,text)
        if len(ids)+max_new>model.max_context:raise ValueError(f"Prompt {index+1} has {len(ids)} tokens; reduce prompt or output length (limit {model.max_context})")
        record={"prompt":text,"rendered_prompt":rendered,"prompt_ids":ids,"prompt_tokens":len(ids),"runs":[]}
        report["prompt_benchmarks"].append(record);save()
        # Use identical prompt, mode, temperature and seed for each pair.
        # Alternate order to expose cold/clock variation rather than bias it.
        for mode in modes:
            model.mode=mode
            for rep in range(min(2,repeats)):
                pair={}
                for speculative in ((False,True) if rep%2==0 else (True,False)):
                    check()
                    kind="mtp_k1" if speculative else "greedy"
                    result=generate(model,ids,stops,max_new,check,speculative=speculative)
                    result.update(mode=mode,kind=kind,repeat=rep,
                                  response=tokenizer.decode(result["generated_ids"],skip_special_tokens=True),
                                  residency=snapshot())
                    result["acceptance"]=result["draft_accepted"]/result["draft_tried"] if result["draft_tried"] else None
                    pair[kind]=result
                    record["runs"].append(result);save()
                    log.warning("Strata prompt %s %s %s: %.2f t/s; %s",index+1,mode,kind,
                                result["decode_tokens_per_second"] or 0,result["response"])
                a,b=pair["greedy"],pair["mtp_k1"]
                exact=a["generated_ids"]==b["generated_ids"] and a["stop_id"]==b["stop_id"]
                b["same_as_greedy"]=exact
                b["first_difference"]=next((i for i,(x,y) in enumerate(zip(a["generated_ids"],b["generated_ids"])) if x!=y),
                    min(len(a["generated_ids"]),len(b["generated_ids"])) if not exact else None)
                b["speedup_vs_greedy"]=(a["decode_seconds"]/b["decode_seconds"] if exact and b["decode_seconds"]>0 else None)
                save()
            if temperature>0:
                result=generate(model,ids,stops,max_new,check,temperature=temperature)
                result.update(mode=mode,kind="sampled",repeat=0,response=tokenizer.decode(result["generated_ids"],skip_special_tokens=True),residency=snapshot())
                record["runs"].append(result);save()
    # Fast activation quantization can change logits between T1 and T2.
    # Record mismatches, never describe divergent generation as equivalent.
    report["mtp_greedy_equivalent"]=all(r.get("same_as_greedy",True) for item in report["prompt_benchmarks"] for r in item["runs"])
    save()

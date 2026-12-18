"""One production-shaped regression, not a policy search."""
from .optimization_benchmark import policy,greedy
from .autonomous_benchmark import generate_window,same_output,QualificationFailure,sync
from ..tokenizer import encode_chat
from ..ops import extension_available
import torch

def configure_native(model,profile="native_integration"):
    if not all(extension_available(op) for op in ("qsa_indexed_out","qsa_select_out","qsa_select_dev_out","gdn_verify_out","gdn_commit_dev","strata_route_out","strata_bf16_out","dense_q8_tc_out","vhead_repack_out","vhead_argmax_out","strata_f32_out","strata_row_rms_out","strata_row_dot_out","dense_i8_exact_out","shared_gu_pair_out","gdn_finish_quant_out","dense_q8_planes_out","hc_norm_quant_out","hc_mix_quant_out")):
        raise RuntimeError("Rebuild extension for indexed QSA and restart")
    policy(model,"runtime_hc_reuse")
    model.pool_kv=True
    model.strata_router=True
    # Previous full prompt report showed no prefill benefit from Q8 WMMA.
    model.tensorcore_q8=False
    model.native_verify_moe=False
    model.target_graphs=True
    model.draft_graphs=True
    model.bitplane_head=True
    # Upstream TF32 scorer is exposed but not silently substituted for
    # the qualified FP32 scoring contract. Enable for a deliberate comparison.
    import os
    model.tensorcore_qsa=os.environ.get('STRATA_QSA_TF32','0')=='1'
    # Select from the existing node profile, not the ComfyUI launch environment.
    native_mode={
        "native_integration":"strata_i8",
        "native_integration_q81":"strata_q81",
        "native_integration_fp32":"fp32",
    }[profile]
    model.mode=native_mode
    model.replay_gdn=True
    model.indexed_cuda=True
    model.qsa_query_tile=32
    model.attention_mode="gqa"
    return native_mode

def run_integration(model,tokenizer,stops,prompt,max_new,run_suite,repeats,include_fast,temperature,
                    check,save,report,snapshot,profile="native_integration",guard=lambda:None):
    native_mode=configure_native(model,profile)
    report["prompt_benchmarks"]=[]
    report["autonomous"]={"profile":profile,"cases":[],"selected_target":"runtime_hc_reuse+fp16_kv+native_radix_qsa+gdn_device_commit+strata_router_bf16+target_verify_graph+device_draft_refresh_chain+short_dense_graph+strata_bitplane_fp32"}
    summary=report["autonomous"]
    summary['tensorcore_qsa']=model.tensorcore_qsa
    summary['activation_mode']=native_mode
    summary['repacked_expert_bytes']=sum(slab.spec.experts*slab.spec.stride for slab in model.blocks if slab.tiled_experts)
    summary['repacked_q8_bytes']=sum(e.size for slab in model.blocks for e in slab.entries.values() if e.layout=='q8_planes16')
    if native_mode=='strata_i8':summary['selected_target']+='+hybrid_native_gu_q81+wide_dense_tile+q81_reuse+long_k4+q8_planes16+expert_tiles16+exact_dense_i8+shared_gu_pair+coalesced_gdn+gdn_finish_q81+hc_fused_q81+prequantized_routing'
    if native_mode!='fp32':summary['selected_target']=summary['selected_target'].replace('strata_bitplane_fp32','strata_bitplane_q81')+'+'+native_mode
    if model.tensorcore_qsa:summary['selected_target']+='+strata_tf32_qsa'
    rendered,ids=encode_chat(tokenizer,prompt)
    tasks=[(prompt,rendered,ids,min(max_new,128),stops)]
    if run_suite:
        source="Design a reliable distributed file indexing service. Discuss queues, retries, incremental indexing, consistency, resource limits, tests, and failure recovery. "
        raw=tokenizer.encode(source,add_special_tokens=False)
        # Deliberately cross the QSA threshold, then sustain actual output.
        length=min(4096,model.max_context-max_new-128)
        body=tokenizer.decode((raw*((length+len(raw)-1)//len(raw)))[:length],skip_special_tokens=True)
        text=body+"\nWrite a detailed technical design with examples."
        r,t=encode_chat(tokenizer,text)
        tasks.append((text,r,t,max_new,set()))
    for text,r,t,budget,eos in tasks:
        if len(t)+budget>model.max_context:raise ValueError("Context limit exceeded")
        item={"prompt":text,"rendered_prompt":r,"prompt_ids":t,"prompt_tokens":len(t),"requested_output":budget,"runs":[]}
        report["prompt_benchmarks"].append(item)
        depth=4 # K6 regressed sustained MTP on the RTX4090.
        item["speculative_depth"]=depth
        for kind in ("greedy","greedy_graph",f"mtp_{depth}_same"):
            check()
            torch.cuda.reset_peak_memory_stats(model.compute_device)
            case={"name":kind,"status":"running"};summary["cases"].append(case);save()
            try:
                if kind=="greedy":data=greedy(model,t,eos,budget,check);ref=data
                elif kind=="greedy_graph":
                    from .graph_greedy import generate_graph_greedy
                    data=generate_graph_greedy(model,t,eos,budget,check)
                    data["same_as_greedy"]=same_output(ref,data)

                else:
                    streamed=[]
                    data=generate_window(model,t,eos,budget,check,depth,"prefix",prefill_chunk=512,
                                         on_tokens=streamed.extend)
                    data["stream_matches_output"]=streamed==data["generated_ids"]
                    if not data["stream_matches_output"]:
                        raise QualificationFailure("Streamed IDs differ from committed output")
                    data["same_as_greedy"]=same_output(ref,data)

                data.update(kind=kind,mode=summary["selected_target"],repeat=0,response=tokenizer.decode(data["generated_ids"],skip_special_tokens=True))
                item["runs"].append(data)
                if kind!="greedy" and not data["same_as_greedy"]:
                    a=ref["generated_ids"];b=data["generated_ids"]
                    at=next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
                    case["first_mismatch"]={"output_index":at,
                        "expected":a[at] if at<len(a) else None,
                        "actual":b[at] if at<len(b) else None,
                        "reference_length":len(a),"candidate_length":len(b),
                        "reference_stop":ref.get("stop_id"),"candidate_stop":data.get("stop_id")}
                    save()
                    if kind.startswith("mtp_"):
                        try:
                            from .parity_diagnostic import diagnose_window
                            case["same_prefix_replay"]=diagnose_window(model,t,a,data,at,check)
                        except Exception as diagnostic_error:
                            case["same_prefix_replay_error"]=str(diagnostic_error)
                    raise QualificationFailure(f"{kind} differs from eager reference at output index {at}")
                sync(model);guard();case.update(status="passed",peak_torch_allocated_bytes=int(torch.cuda.max_memory_allocated(model.compute_device)),residency=snapshot())
            except BaseException as exc:
                case.update(status="failed",error=str(exc));save();raise
            save()
    summary["complete"]=True
    summary["counts"]={"passed":len(summary["cases"]),"failed":0,"skipped":0}
    save()

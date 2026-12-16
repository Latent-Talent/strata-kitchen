"""Actual connected Qwen4 forward and greedy token-ID generation benchmark."""
from datetime import datetime,timezone
import logging,gc,traceback,uuid
from pathlib import Path
from time import perf_counter
import torch
from ..checkpoint import Checkpoint,metadata
from ..ops import load_extension
from .qwen4_model import Qwen4TextModel,RequestState,GIB
from .checkpoint_sequence import host_available
from .qualification import _write_report,_memory,_library,_revision,_now,ROOT
from .probe import _pending,_check_pending,_snapshot
from .headless import _unload
log=logging.getLogger(__name__)
STAGES=("inventory","assemble_model","gpu_admission","cpu_tables","cold_forward","chunk_parity","prefill_decode","mtp_teacher_forced","cleanup")
PROMPT_STAGES=("inventory","assemble_model","gpu_admission","cpu_tables","prompt_responses","cleanup")
AUTONOMOUS_STAGES=("inventory","assemble_model","gpu_admission","cpu_tables","prompt_responses","native_reload","cleanup")

def finite(x):
    if not torch.isfinite(x).all():raise RuntimeError("Nonfinite model logits/hidden")

def compare(a,b):
    finite(a);finite(b)
    return {"normalized_max_error":((a-b).abs().amax(-1)/b.abs().amax(-1).clamp_min(1e-6)).max().item(),
            "cosine_min":torch.nn.functional.cosine_similarity(a,b,dim=-1).min().item(),
            "argmax_matches":int((a.argmax(-1)==b.argmax(-1)).sum()),"rows":len(a)}

@torch.no_grad()
def run_model(output_dir,model_path,iterations=50,repeats=3,include_fused=False,progress=None,prompt_options=None):
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    import comfy.memory_management as memory
    directory=Path(output_dir)/"strata-kitchen";directory.mkdir(parents=True,exist_ok=True)
    autonomous=prompt_options is not None and "profile" in prompt_options
    active_stages=AUTONOMOUS_STAGES if autonomous else PROMPT_STAGES if prompt_options is not None else STAGES
    path=directory/(("checkpoint-prompts-" if prompt_options is not None else "checkpoint-model-")+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]+".json")
    report={"schema":"strata-kitchen-checkpoint-model-v1","status":"running","started_utc":_now(),
            "scope":"connected actual Qwen4exp short-context text forward, greedy token-ID decode and teacher-forced MTP; no independent reference-engine logits or speculative acceleration yet",
            "environment":{"strata_commit":_revision(ROOT),"comfy_commit":_revision(Path(mm.__file__).resolve().parents[1]),
                           "torch":str(torch.__version__),"allocator":torch.cuda.get_allocator_backend()},
            "stages":[],"benchmarks":[],"settings":{"iterations":iterations,"repeats":repeats,"fast_candidate":include_fused}}
    if prompt_options is not None:
        report.update(schema="strata-kitchen-checkpoint-prompts-v1",scope="real GGUF-tokenized chat prompts, greedy and K1 speculative decoding, optional sampled generation; short context only; no independent reference-engine logits")
    if autonomous:report.update(schema="strata-kitchen-autonomous-v1",scope="actual prompt responses, one-load multi-policy qualification, prefill, batched GDN, MTP depths and prefix commit, native reload; bounded context")
    model=None;patcher=None;current=None;device=None;pending=None
    def save():_write_report(path,report)
    def check():mm.throw_exception_if_processing_interrupted()
    def stage(name):
        nonlocal current
        check();current={"name":name,"status":"running","started_utc":_now()};report["stages"].append(current);save()
        log.warning("Strata actual model %s/%s: %s",len(report["stages"]),len(active_stages),name)
    def done():
        current.update(status="passed",finished_utc=_now());save()
        if progress:progress(len(report["stages"]))
    def synchronize():torch.cuda.synchronize(device)
    def measure(fn):
        synchronize();start=perf_counter();result=fn();synchronize()
        return result,perf_counter()-start
    save()
    try:
        stage("inventory")
        if not 1<=iterations<=200 or not 1<=repeats<=5:raise ValueError("Invalid settings")
        device=torch.device(mm.get_torch_device())
        if device.type!="cuda" or torch.cuda.get_device_capability(device)!=(8,9) or not memory.aimdo_enabled or mp.CoreModelPatcher is not mp.ModelPatcherDynamic:raise RuntimeError("Requires SM89 native dynamic AIMDO")
        if mm.loaded_models() or getattr(mm,"PENDING_VBAR_CASTS",{}):raise RuntimeError("Use fresh idle ComfyUI")
        lib,digest=_library();load_extension(lib)
        report["environment"].update(gpu=torch.cuda.get_device_name(device),extension_sha256=digest)
        report["before"]=_memory(torch,device,mm);pending=_pending(mm)
        ckpt=Checkpoint(model_path);report["inventory"]=ckpt.inventory()
        vocab=metadata(ckpt.readers[0],"tokenizer.ggml.tokens")
        if not isinstance(vocab,(list,tuple)) or not vocab:raise RuntimeError("GGUF vocabulary unavailable")
        # Use exact vocabulary pieces, avoiding a guessed tokenizer or chat template.
        pieces=["The","Ġcapital","Ġof","ĠFrance","Ġis"]
        lookup={s:i for i,s in enumerate(vocab) if s in pieces}
        if all(s in lookup for s in pieces):
            tokens=[lookup[s] for s in pieces];prompt="The capital of France is"
        else:
            tokens=[100,200,300,400,500];prompt=None
        report["prompt"]={"text_if_exact_pieces":prompt,"ids":tokens,"pieces":[vocab[i] for i in tokens]}
        if prompt_options is not None:
            from ..tokenizer import build_tokenizer
            tokenizer,stops,report["tokenizer"]=build_tokenizer(ckpt)
        done()
        stage("assemble_model")
        start=perf_counter()
        report["assembly_progress"]=[]
        def assembled(i,staged,available):
            report["assembly_progress"].append({"layer":i,"staged_bytes":staged,"host_available_bytes":available})
            save()
        model=Qwen4TextModel(ckpt,device,check,host_available,on_assembly=assembled,
            tile_experts=prompt_options is not None and prompt_options.get('profile')=='native_integration')
        if prompt_options is not None and prompt_options.get("profile") in ("long_context","native_integration","native_integration_fp32","native_integration_q81"):
            model.enable_sparse_qsa(8192)
        report["assembly_seconds"]=perf_counter()-start;report["budget"]=model.budget
        report["config"]={"base_layers":model.n,"max_context":model.max_context,"max_batch":model.max_batch,"qsa_all_visible_budget":model.qsa_budget,
                          "hidden":model.h,"hc":model.hc,"gdn_key_heads":model.hk,"gdn_value_heads":model.hv,
                          "rope_dim":model.nrot,"rope_base":model.rope_base,"rope_factor":model.rope_factor,
                          "route_scale":model.route_scale,"rms_eps":model.eps}
        done()
        stage("gpu_admission")
        patcher=mp.CoreModelPatcher(model,device,torch.device("cpu"),fast_disk=True)
        if not patcher.is_dynamic():raise RuntimeError("Expected dynamic model owner")
        start=perf_counter();mm.load_models_gpu([patcher],memory_required=1024**3);synchronize()
        report["admission_seconds"]=perf_counter()-start
        # Populate the existing native owner before allocating the PLE RAM
        # table. A single scoped lease at a time, no manual VRAM cache.
        import comfy.ops as ops
        report["gpu_admission"]=[]
        start=perf_counter()
        for i,slab in enumerate(list(model.blocks)+[model.head]):
            check()
            with ops.CastBiasWeightContext(slab.bank,input=None,dtype=torch.uint8,device=device,bias_dtype=torch.uint8,offloadable=True) as (raw,bias):
                if bias is not None or raw.device!=device or raw.numel()!=slab.bank.weight.numel():raise RuntimeError("Invalid file-backed native lease")
                # Compare small samples, never expand or read back a full slab.
                flat=raw.reshape(-1);src=slab.bank.weight.reshape(-1)
                for lo in (0,max(0,flat.numel()-64)):
                    if not torch.equal(flat[lo:lo+64].cpu(),src[lo:lo+64].cpu()):raise RuntimeError("File-backed GPU slab byte mismatch")
                del flat,src,raw
            synchronize();_check_pending(mm,pending)
            if i==0 or (i+1)%5==0 or i==len(model.blocks):
                m=_snapshot(patcher,device);m.update(slab=i,host_available_bytes=host_available())
                report["gpu_admission"].append(m);save()
                log.warning("Strata GPU admission slab %s/%s: %.2f GiB native, %.2f GiB free",i+1,len(model.blocks)+1,m["native_loaded_bytes"]/GIB,m["driver_free_bytes"]/GIB)
                if m["host_available_bytes"] is not None and m["host_available_bytes"]<2*GIB:raise RuntimeError("Host memory pressure during native admission")
        report["gpu_fault_seconds"]=perf_counter()-start
        if _snapshot(patcher,device)["native_loaded_bytes"]<model.raw_bytes:raise RuntimeError("Complete file-backed model residency not retained")
        done()
        stage("cpu_tables")
        start=perf_counter();model.own_tables(ckpt,check,host_available)
        report["cpu_table_seconds"]=perf_counter()-start
        report["after_tables"]={"host_available_bytes":host_available(),**_snapshot(patcher,device)}
        del ckpt,slab
        done()
        if prompt_options is not None:
            stage("prompt_responses")
            if "profile" in prompt_options:
                from .autonomous_benchmark import run_autonomous
                if prompt_options.get("profile") in ("native_integration","native_integration_fp32","native_integration_q81"):
                    from .integration import run_integration as run_autonomous
                elif prompt_options.get("profile") in ("optimization","parity","stride","streamline","long_context"):
                    from .optimization_benchmark import run_optimization as run_autonomous
                def guard():
                    _check_pending(mm,pending)
                    m=_snapshot(patcher,device)
                    if m["native_loaded_bytes"]<model.raw_bytes:raise RuntimeError("Lost full native model residency")
                    if m["driver_free_bytes"]<512*1024**2:raise RuntimeError("VRAM headroom below 512 MiB")
                run_autonomous(model,tokenizer,stops,**prompt_options,repeats=repeats,include_fast=include_fused,
                    check=check,save=save,report=report,snapshot=lambda:_snapshot(patcher,device),guard=guard)
            else:
                from .prompt_benchmark import run_prompts
                run_prompts(model,tokenizer,stops,**prompt_options,repeats=repeats,include_fast=include_fused,
                            check=check,save=save,report=report,snapshot=lambda:_snapshot(patcher,device))
            _check_pending(mm,pending)
        else:
            stage("cold_forward")
            model.mode="fp32"
            state=RequestState()
            report["cold_layers"]=[]
            def on_layer(i,h):
                if i==0 or (i+1)%10==0 or i==model.n-1:
                    synchronize()
                    finite(h)
                    m=_snapshot(patcher,device)
                    report["cold_layers"].append({"layer":i,**m,"hidden_rms":h.square().mean().sqrt().item()})
                    log.warning("Strata cold forward layer %s/%s: %.2f GiB resident, %.2f GiB free",i+1,model.n,m["native_loaded_bytes"]/GIB,m["driver_free_bytes"]/GIB)
                    save()
            (logits,hidden),secs=measure(lambda:model(tokens,state,check,all_logits=True,on_layer=on_layer))
            finite(logits);finite(hidden)
            cold_logits=logits.cpu();cold_hidden=hidden.cpu()
            report["cold_forward"]={"seconds":secs,"tokens":len(tokens),"last_top_ids":logits[-1].topk(8).indices.cpu().tolist(),
                                   "last_top_values":logits[-1].topk(8).values.cpu().tolist(),"native":_snapshot(patcher,device)}
            _check_pending(mm,pending);save()
            log.warning("Strata connected base forward: %.3f s, %.2f GiB native",secs,report["cold_forward"]["native"]["native_loaded_bytes"]/GIB)
            del state,logits,hidden,on_layer;done()
            stage("chunk_parity")
            state=RequestState()
            chunks=[];hchunks=[]
            for subset in (tokens[:2],tokens[2:]):
                y,h=model(subset,state,check,all_logits=True)
                chunks.append(y.cpu());hchunks.append(h.cpu())
            report["chunk_parity"]={"logits":compare(torch.cat(chunks),cold_logits),
                                     "hidden":compare(torch.cat(hchunks).flatten(1),cold_hidden.flatten(1))}
            save()
            if report["chunk_parity"]["logits"]["normalized_max_error"]>0.005 or report["chunk_parity"]["hidden"]["normalized_max_error"]>0.005:
                raise RuntimeError("Connected FP32 chunk parity exceeded 0.5% normalized tolerance")
            if report["chunk_parity"]["logits"]["argmax_matches"]!=len(tokens):raise RuntimeError("Connected FP32 chunk argmax mismatch")
            del state,chunks,hchunks,y,h;done()
            stage("prefill_decode")
            # Real forward benchmark at short context, last logits only. Same
            # prompt IDs in both modes; no QSA pruning needed at these lengths.
            modes=["fp32"]+(["fast"] if include_fused else [])
            report["effective_workload"]={"prefill_repeats":min(repeats,2),"decode_steps_cap":16,"mtp_steps_cap":8,"iterations_setting_used":False}
            for mode in modes:
                model.mode=mode
                for count in (16,64,128):
                    if count+16>model.max_context:continue
                    ids=(tokens*((count+len(tokens)-1)//len(tokens)))[:count]
                    samples=[]
                    for rep in range(min(repeats,2)):
                        check();state=RequestState()
                        (y,h),secs=measure(lambda:model(ids,state,check))
                        finite(y);finite(h)
                        samples.append({"seconds":secs,"tokens_per_second":count/secs,"top_token":int(y[-1].argmax())})
                        del state,y,h
                    report["benchmarks"].append({"mode":mode,"kind":"prefill","tokens":count,"samples":samples});save()
                state=RequestState()
                (y,h),secs=measure(lambda:model(tokens,state,check))
                generated=[];latencies=[]
                count=min(16,model.max_context-len(tokens))
                for j in range(count):
                    check();token=int(y[-1].argmax());generated.append(token)
                    (y,h),elapsed=measure(lambda:model([token],state,check))
                    finite(y);finite(h);latencies.append(elapsed)
                report["benchmarks"].append({"mode":mode,"kind":"greedy_decode","prompt_tokens":len(tokens),
                      "generated_ids":generated,"generated_pieces":[vocab[i] for i in generated],
                      "seconds_per_step":latencies,"tokens_per_second":len(latencies)/sum(latencies)})
                save();del state,y,h
            done()
            stage("mtp_teacher_forced")
            model.mode="fast" if include_fused else "fp32"
            target=RequestState();draft=RequestState(position=1)
            (y,h),_=measure(lambda:model(tokens,target,check,all_logits=True))
            # Pair preceding target hidden at position p with actual token p+1.
            seed_logits,seed_hidden=model.draft(tokens[1:],h[:-1],draft,check)
            finite(seed_logits);finite(seed_hidden);del seed_logits,seed_hidden
            prev=h[-1:].contiguous()
            records=[]
            for j in range(min(8,model.max_context-len(tokens))):
                token=int(y[-1].argmax())
                (dy,dh),ds=measure(lambda:model.draft([token],prev,draft,check))
                (y,h),ts=measure(lambda:model([token],target,check))
                finite(dy);finite(dh);finite(y)
                proposed=int(dy[-1].argmax());actual=int(y[-1].argmax())
                records.append({"input_token":token,"draft_next":proposed,"target_next":actual,"match":proposed==actual,
                                "draft_seconds":ds,"target_seconds":ts})
                prev=h[-1:].contiguous();report["mtp"]={"mode":model.mode,"steps":records,
                    "greedy_match_fraction":sum(x["match"] for x in records)/len(records),"scope":"teacher-forced single-draft verification, not speculative decoding"};save()
            del target,draft,y,h,dy,dh,prev
        synchronize();_check_pending(mm,pending)
        report["all_model_resident"]=_snapshot(patcher,device)
        if report["all_model_resident"]["native_loaded_bytes"]<model.raw_bytes:
            raise RuntimeError("Complete model slab residency was not retained")
        done()
        if autonomous:
            stage("native_reload")
            from .autonomous_benchmark import configure
            configure(model,"fp32_step")
            y,h=model(tokens,RequestState(),check);ref=y.cpu();del y,h
            synchronize()
            before=_snapshot(patcher,device)
            freed=patcher.partially_unload(patcher.offload_device,before["native_loaded_bytes"])
            synchronize();evicted=_snapshot(patcher,device)
            report["native_reload"]={"before":before,"reported_freed_bytes":int(freed),"after_eviction":evicted};save()
            if not freed or evicted["native_loaded_bytes"]!=0:raise RuntimeError("Native reload test: incomplete eviction")
            start=perf_counter()
            mm.load_models_gpu([patcher],memory_required=1024**3)
            for slab in list(model.blocks)+[model.head]:
                check()
                with ops.CastBiasWeightContext(slab.bank,input=None,dtype=torch.uint8,device=device,bias_dtype=torch.uint8,offloadable=True) as (raw,bias):
                    if bias is not None or raw.device!=device:raise RuntimeError("Invalid reload lease")
                    del raw
            synchronize();_check_pending(mm,pending)
            report["native_reload"].update(seconds=perf_counter()-start,reloaded=_snapshot(patcher,device))
            y,h=model(tokens,RequestState(),check);synchronize()
            report["native_reload"]["parity"]=compare(y.cpu(),ref);save()
            del y,h,ref,slab
            if report["native_reload"]["reloaded"]["native_loaded_bytes"]<model.raw_bytes or report["native_reload"]["parity"]["normalized_max_error"]>0.005 or report["native_reload"]["parity"]["argmax_matches"]!=1:
                raise RuntimeError("Native reload parity or residency failed")
            done()
        stage("cleanup")
        _unload(mm,patcher,device);_check_pending(mm,pending)
        report["final_native"]=_snapshot(patcher,device)
        if report["final_native"]["native_loaded_bytes"]!=0:raise RuntimeError("Native model not reclaimed")
        patcher=None;model=None;gc.collect();synchronize()
        report["after"]=_memory(torch,device,mm)
        if report["after"]["loaded_model_count"] or report["after"]["pending_vbar_casts"]:raise RuntimeError("Native cleanup incomplete")
        report["status"]="partial" if not report.get("autonomous",{}).get("complete",True) else "passed";done()
    except Exception as exc:
        report.update(status="failed",error=str(exc),traceback=traceback.format_exc())
        if current:current.update(status="failed",finished_utc=_now(),error=str(exc))
        log.exception("Strata actual model benchmark failed")
    except BaseException:
        report.update(status="interrupted",traceback=traceback.format_exc())
        if current:current.update(status="interrupted",finished_utc=_now())
        raise
    finally:
        if patcher is not None:
            try:
                _unload(mm,patcher,device);_check_pending(mm,pending)
                report["final_native"]=_snapshot(patcher,device)
            except Exception as exc:
                report.update(status="failed",cleanup_error=str(exc));log.exception("Native model cleanup failed")
        from .console_results import log_best
        log_best(report)
        report["finished_utc"]=_now();save()
        log.warning("Strata actual model %s: %s",report["status"],path)
    return path,report

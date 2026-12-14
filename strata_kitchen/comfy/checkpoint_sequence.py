"""Sequential actual-checkpoint qualification with a single native model owner.

This is a routed expert-stack diagnostic, not transformer generation.
All native leases are scoped to individual layer calls.
"""
from datetime import datetime,timezone
import logging
from pathlib import Path
from time import perf_counter
import statistics
import traceback
import uuid
import gc

import numpy as np
import torch
from ..checkpoint import Checkpoint,pack_layer,check_gguf_decode
from ..checkpoint_rows import PhysicalRows,decode_rows
from ..routed import dense_reference,check_parity,grouped_out,workspace
from ..q81 import q81_workspace,q81_moe_out,staged_reference,quantize_reference
from ..ops import load_extension
from .model_bank import PackedExpertBank
from .qualification import _write_report,_memory,_library,_revision,_now,ROOT
from .probe import _pending,_check_pending,_snapshot
from .headless import _unload

log=logging.getLogger(__name__)
GIB=1024**3
MIB=1024**2
PAGE=32*MIB
STAGES=("inventory","auxiliary_rows","pack_all","cold_admission","warm_sweeps","evict_reload","cleanup")

def host_available():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):return int(line.split()[1])*1024
    except OSError:pass
    return None

def aligned_budget(sizes):
    return sum((n+PAGE-1)//PAGE*PAGE for n in sizes)

def get_layers(ckpt,limit):
    items=[v for v in ckpt.layers if v["role"]=="base"]
    supported=[v for v in items if v["status"]=="supported"]
    if not supported or len(supported)!=len(items):
        raise RuntimeError("Not all base expert banks are compatible")
    if limit:
        supported=supported[:limit]
    return supported

def routed_input(router,t,k,seed,device):
    x=torch.randn(t,router.shape[1],generator=torch.Generator().manual_seed(seed))
    x=x/x.square().mean(-1,keepdim=True).sqrt()
    scores,ids=(x@router.t()).softmax(-1).topk(k,dim=-1)
    scores=scores/scores.sum(-1,keepdim=True)
    return (x,ids,scores),tuple(v.to(device) for v in (x,ids,scores))

def timing_sweep(fn,device,iterations,repeats,check):
    samples=[]
    fn()
    torch.cuda.synchronize(device)
    for rep in range(repeats):
        check()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        before=perf_counter()
        for i in range(iterations):
            check()
            fn()
        end.record()
        end.synchronize()
        samples.append({"wall_ms":(perf_counter()-before)*1000/iterations,
                        "stream_ms":start.elapsed_time(end)/iterations})
    return {key:statistics.median(s[key] for s in samples) for key in samples[0]}|{"samples":samples}

def auxiliary(ckpt,device,check,save,record):
    from gguf.quants import dequantize as oracle
    names=["token_embd.weight","output.weight","blk.0.attn_qkv_gate.weight",
           "per_layer_token_embd.weight"]
    if ckpt.nextn_predict_layers:
        names.extend(f"blk.{ckpt.block_count}.{suffix}" for suffix in
                     ("ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight","nextn.eh_proj.weight"))
    for name in names:
        check()
        if name not in ckpt.tensors:
            record.append({"tensor":name,"status":"absent"});save();continue
        t=ckpt.tensors[name]
        if t.tensor_type.name not in ("Q4_0","Q8_0","IQ4_NL"):
            record.append({"tensor":name,"format":t.tensor_type.name,"status":"unsupported"});save();continue
        table=PhysicalRows(t)
        item={"tensor":name,"format":table.format,"rows":table.rows,"cols":table.cols,
              "source_bytes":table.raw.nbytes,"cases":[]}
        record.append(item);save()
        rng=np.random.default_rng(71)
        for count in (1,16,128,512):
            check()
            ids=rng.integers(0,table.rows,size=count)
            ids[0]=0
            if count>1:ids[-1]=table.rows-1
            start=perf_counter()
            raw=table.gather(ids)
            gather_ms=(perf_counter()-start)*1000
            start=perf_counter()
            dense=decode_rows(raw,table.format)
            cpu_decode_ms=(perf_counter()-start)*1000
            ref=torch.from_numpy(np.array(oracle(raw.numpy(),t.tensor_type),copy=True))
            torch.testing.assert_close(dense,ref,rtol=2e-6,atol=1e-7)
            if name=="per_layer_token_embd.weight":
                # PLE stays mapped in CPU memory. Transfer only gathered
                # decoded vectors, never the 10+ GiB table.
                start=perf_counter()
                gpu=dense.to(device)
                torch.cuda.synchronize(device)
                gpu_ms=(perf_counter()-start)*1000
                torch.testing.assert_close(gpu.cpu(),ref,rtol=2e-6,atol=1e-7)
                transfer=dense.nbytes
                operation="cpu_lookup_selected_rows_to_gpu"
            else:
                start=perf_counter()
                packed=raw.to(device)
                gpu=decode_rows(packed,table.format)
                torch.cuda.synchronize(device)
                gpu_ms=(perf_counter()-start)*1000
                torch.testing.assert_close(gpu.cpu(),ref,rtol=2e-6,atol=1e-7)
                x=torch.linspace(-0.1,0.1,table.cols,device=device)
                y=gpu@x
                expected=ref.double()@x.cpu().double()
                bound=ref.double().abs()@x.cpu().double().abs()
                if not torch.all((y.cpu().double()-expected).abs()<=2e-5*bound+1e-6):
                    raise RuntimeError("Sampled dense GEMV parity failed")
                transfer=raw.nbytes
                operation="selected_packed_rows_gpu_decode_and_gemv"
                del packed,x,y
            item["cases"].append({"physical_rows":count,"gather_ms":gather_ms,
                "cpu_decode_ms":cpu_decode_ms,"gpu_transfer_decode_ms":gpu_ms,
                "transfer_bytes":transfer,"max_decode_error":(dense-ref).abs().max().item(),
                "operation":operation})
            del gpu,raw,dense,ref
        item["status"]="passed";save()

@torch.no_grad()
def run_sequence(output_dir,model_path,iterations=50,repeats=3,include_fused=False,
                 bank_limit=0,progress=None):
    import comfy.ops as ops
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    import comfy.memory_management as memory
    directory=Path(output_dir)/"strata-kitchen";directory.mkdir(parents=True,exist_ok=True)
    path=directory/("checkpoint-sequence-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]+".json")
    report={"schema":"strata-kitchen-checkpoint-sequence-v1","status":"running","started_utc":_now(),
            "scope":"actual GGUF auxiliary rows and all base routed expert banks; independent artificial hidden states per layer; not transformer or MTP generation",
            "settings":{"iterations":iterations,"repeats":repeats,"include_fused":include_fused,"bank_limit":bank_limit},
            "environment":{"strata_commit":_revision(ROOT),"comfy_commit":_revision(Path(mm.__file__).resolve().parents[1]),
                           "torch":str(torch.__version__),"allocator":torch.cuda.get_allocator_backend()},
            "stages":[],"banks":[],"auxiliary":[],"warm_sweeps":[]}
    patcher=None;owner=None;device=None;ckpt=None
    pending=None
    routers=[];inputs=[];refs=[]
    current=None
    def save():_write_report(path,report)
    def stage(name):
        nonlocal current
        current={"name":name,"status":"running","started_utc":_now()}
        report["stages"].append(current);save()
        log.warning("Strata checkpoint sequence %s/%s: %s",len(report["stages"]),len(STAGES),name)
    def done():
        current.update(status="passed",finished_utc=_now())
        save()
        if progress:progress(len(report["stages"]))
    def check():mm.throw_exception_if_processing_interrupted()
    def mem():
        return _snapshot(patcher,device)
    def log_mem(label):
        m=mem()
        log.warning("Strata %s: native resident %.3f GiB, driver free %.3f GiB",
                    label,m["native_loaded_bytes"]/GIB,m["driver_free_bytes"]/GIB)
        return m
    save()
    try:
        stage("inventory")
        if not 1<=iterations<=200 or not 1<=repeats<=5 or not 0<=bank_limit<=256:
            raise ValueError("Invalid sequence settings")
        device=torch.device(mm.get_torch_device())
        if device.type!="cuda" or torch.cuda.get_device_capability(device)!=(8,9) or not memory.aimdo_enabled or mp.CoreModelPatcher is not mp.ModelPatcherDynamic:
            raise RuntimeError("Requires SM89 with native dynamic AIMDO")
        if mm.loaded_models() or getattr(mm,"PENDING_VBAR_CASTS",{}):
            raise RuntimeError("Use a freshly restarted idle ComfyUI; do not evict unrelated models")
        library,digest=_library();load_extension(library)
        report["environment"].update(gpu=torch.cuda.get_device_name(device),extension_sha256=digest)
        report["before"]=_memory(torch,device,mm)
        pending=_pending(mm)
        ckpt=Checkpoint(model_path)
        report["inventory"]=ckpt.inventory()
        selected=get_layers(ckpt,bank_limit)
        total=sum(v["packed_bytes"] for v in selected)
        budget=aligned_budget([v["packed_bytes"] for v in selected])
        avail=host_available()
        report["budget"]={"banks":len(selected),"raw_bytes":total,"estimated_native_bytes":budget,
                          "host_available_bytes":avail,"driver_free_bytes":report["before"]["driver_free_bytes"],
                          "gpu_headroom_bytes":3*GIB,"host_headroom_bytes":8*GIB}
        save()
        if report["before"]["driver_free_bytes"]<budget+3*GIB:
            raise RuntimeError("Insufficient VRAM for simultaneous expert residency plus 3 GiB headroom; reduce bank_limit")
        if avail is not None and avail<total+8*GIB:
            raise RuntimeError("Insufficient host RAM for expert banks plus 8 GiB headroom; reduce bank_limit")
        done()
        stage("auxiliary_rows")
        auxiliary(ckpt,device,check,save,report["auxiliary"])
        done()
        stage("pack_all")
        class Owner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.device=torch.device("cpu")
                self.banks=torch.nn.ModuleList()
            def get_dtype(self):return torch.uint8
        owner=Owner()
        for v in selected:
            check()
            start=perf_counter()
            idx=v["layer"]
            spec,cpu,router,digest=pack_layer(ckpt.tensors,idx)
            bank=PackedExpertBank(spec,cpu)
            owner.banks.append(bank);routers.append(router)
            item={"layer":idx,"bytes":cpu.nbytes,"sha256":digest,"pack_seconds":perf_counter()-start,
                  "oracle":check_gguf_decode(ckpt.tensors,idx,cpu,spec)}
            report["banks"].append(item);save()
            log.warning("Strata packed bank %s/%s (layer %s)",len(owner.banks),len(selected),idx)
            del bank,cpu,router
        patcher=mp.CoreModelPatcher(owner,device,torch.device("cpu"))
        if not patcher.is_dynamic():raise RuntimeError("Expected dynamic model owner")
        done()
        stage("cold_admission")
        start=perf_counter()
        mm.load_models_gpu([patcher],memory_required=512*MIB)
        torch.cuda.synchronize(device)
        report["admission_seconds"]=perf_counter()-start
        report["cold_before"]=mem()
        for j,(bank,router,item) in enumerate(zip(owner.banks,routers,report["banks"])):
            check()
            spec=bank.spec
            k=ckpt.top_k
            if k>spec.experts:raise RuntimeError("Invalid model top_k")
            host,dev=routed_input(router,1,k,1010+j,device)
            inputs.append(dev)
            x,ids,scores=dev
            plan,mid,parts,out=workspace(spec,1,k,device)
            start=perf_counter()
            with ops.CastBiasWeightContext(bank.bank,input=None,dtype=torch.uint8,device=device,bias_dtype=torch.uint8,offloadable=True) as (weight,bias):
                if bias is not None or weight.device!=device:raise RuntimeError("Invalid native lease")
                # Check real bytes from first/middle/last expert, both ends.
                src=bank.bank.weight
                for e in (0,spec.experts//2,spec.experts-1):
                    for lo in (0,spec.stride-128):
                        if not torch.equal(weight[e,lo:lo+128].cpu(),src[e,lo:lo+128].cpu()):
                            raise RuntimeError("Native expert bytes changed")
                grouped_out(weight,spec,x,ids,scores,plan,mid,parts,out,tile=1)
                del weight,src
            torch.cuda.synchronize(device);_check_pending(mm,pending)
            item["cold_cast_compute_ms"]=(perf_counter()-start)*1000
            if j in (0,len(selected)//2,len(selected)-1):
                ref,_=dense_reference(bank.bank.weight.cpu(),spec,*host)
                item["cold_cpu_reference_error"]=check_parity(out,ref)
            refs.append(out.cpu())
            item["cold_residency"]=log_mem("layer "+str(item["layer"]))
            if not hasattr(bank.bank,"_v"):raise RuntimeError("Expected native VBAR bank")
            save()
            del plan,mid,parts,out,host
        report["all_resident"]=log_mem("all expert banks")
        # Native reported residency is not Torch's allocated counter.
        # Do not claim all banks coexist if paging evicted earlier banks.
        if report["all_resident"]["native_loaded_bytes"]<total:
            raise RuntimeError("Native owner did not retain all selected packed banks simultaneously")
        done()
        stage("warm_sweeps")
        # Precompute routing for each layer independently, not fake a
        # transformer hidden-state chain. Time the module calls, not routing.
        modes=["fp32","group32"]+(["fused8","fused16"] if include_fused else [])
        it=min(iterations,5)
        for t in (1,4,16,64):
            check()
            cases=[routed_input(router,t,ckpt.top_k,2000+j+t,device) for j,router in enumerate(routers)]
            baseline=[]
            # Reference outputs from previously qualified FP32 path.
            for bank,(_,dev) in zip(owner.banks,cases):
                bank.mode="fp32";baseline.append(bank(*dev).cpu())
            for mode in modes:
                check()
                for bank in owner.banks:bank.mode=mode
                errors=[]
                for j,(bank,(host,dev),fp) in enumerate(zip(owner.banks,cases,baseline)):
                    result=bank(*dev)
                    if not torch.isfinite(result).all():raise RuntimeError("Nonfinite module output")
                    delta=((result.cpu()-fp).abs().amax(-1)/fp.abs().amax(-1).clamp_min(1e-8)).max().item()
                    item={"layer":report["banks"][j]["layer"],"activation_delta":delta}
                    if mode=="fp32":item["module_error"]=check_parity(result,fp)
                    elif j in (0,len(selected)//2,len(selected)-1):
                        # Match the exact module kernel, quantized images and
                        # independent FP64 dot oracle on first token.
                        spec=bank.spec
                        x,ids,scores=dev
                        plan,mid,parts,out,xq,hq=q81_workspace(spec,t,ckpt.top_k,device)
                        with ops.CastBiasWeightContext(bank.bank,input=None,dtype=torch.uint8,device=device,bias_dtype=torch.uint8,offloadable=True) as (weight,bias):
                            if bias is not None or weight.device!=device:raise RuntimeError("Invalid native lease")
                            q81_moe_out(weight,spec,x,ids,scores,plan,mid,parts,out,xq,hq,group32=True,
                                        fused_subwarp={"group32":0,"fused8":8,"fused16":16}[mode])
                            del weight
                        xc,hc=xq.cpu(),hq.cpu()
                        if not torch.equal(xc,quantize_reference(host[0])) or not torch.equal(hc,quantize_reference(mid.reshape(-1,spec.intermediate).cpu())):
                            raise RuntimeError("Activation byte parity failed in "+mode)
                        m,p,y=staged_reference(bank.bank.weight.cpu(),spec,xc[:1],hc[:ckpt.top_k],host[1][:1],host[2][:1])
                        item.update(module_error=check_parity(result,out),mid_error=check_parity(mid[:1],m),
                                    parts_error=check_parity(parts[:1],p),output_error=check_parity(out[:1],y),
                                    activation_byte_parity=True)
                        del plan,mid,parts,out,xq,hq,xc,hc,m,p,y
                    errors.append(item)
                    del result
                torch.cuda.synchronize(device);_check_pending(mm,pending)
                def sweep():
                    for bank,(_,dev) in zip(owner.banks,cases):
                        bank(*dev)
                times=timing_sweep(sweep,device,it,repeats,check)
                resident=log_mem(f"{mode} {t} tokens")
                if resident["native_loaded_bytes"]<total:raise RuntimeError("Lost simultaneous residency during warm sweep")
                report["warm_sweeps"].append({"tokens":t,"mode":mode,"banks":len(selected),"iterations":it,
                    "timing":times,"residency":resident,"errors":errors})
                save()
            del cases,baseline
        done()
        stage("evict_reload")
        for cycle in range(2):
            check()
            before=mem()
            freed=patcher.partially_unload(patcher.offload_device,before["native_loaded_bytes"])
            torch.cuda.synchronize(device)
            after=log_mem("evicted")
            record={"cycle":cycle+1,"before":before,"native_reported_freed_bytes":int(freed),"after_eviction":after}
            report.setdefault("eviction_cycles",[]).append(record);save()
            if not freed or after["native_loaded_bytes"]!=0:raise RuntimeError("Incomplete expert stack eviction")
            start=perf_counter()
            mm.load_models_gpu([patcher],memory_required=512*MIB)
            errors=[]
            for bank,dev,ref in zip(owner.banks,inputs,refs):
                check()
                bank.mode="fp32"
                errors.append(check_parity(bank(*dev),ref))
            torch.cuda.synchronize(device);_check_pending(mm,pending)
            record.update(reload_sweep_seconds=perf_counter()-start,reload=log_mem("reacquired"),max_error=max(errors))
            save()
            if record["reload"]["native_loaded_bytes"]<total:raise RuntimeError("Incomplete reload residency")
        done()
        stage("cleanup")
        _unload(mm,patcher,device)
        _check_pending(mm,pending)
        report["final_native"]=mem()
        if report["final_native"]["native_loaded_bytes"]!=0:raise RuntimeError("Native owner not fully reclaimed")
        patcher=None;owner=None
        # Last loop variables can retain a bank or a CUDA input until the
        # function returns; clear explicit references before final snapshot.
        bank=None;dev=None;x=None;ids=None;scores=None;sweep=None
        inputs.clear();refs.clear();routers.clear();ckpt=None
        gc.collect()
        torch.cuda.synchronize(device)
        report["after"]=_memory(torch,device,mm)
        report["status"]="passed"
        done()
    except Exception as exc:
        report.update(status="failed",error=str(exc),traceback=traceback.format_exc())
        if current:current.update(status="failed",finished_utc=_now(),error=str(exc))
        log.exception("Strata checkpoint sequence failed")
    except BaseException:
        report.update(status="interrupted",traceback=traceback.format_exc())
        if current:current.update(status="interrupted",finished_utc=_now())
        raise
    finally:
        if patcher is not None:
            try:
                _unload(mm,patcher,device)
                _check_pending(mm,pending)
                report["final_native"]=_snapshot(patcher,device)
            except Exception as exc:
                report.update(status="failed",cleanup_error=str(exc))
                log.exception("Strata sequence cleanup failed")
        report["finished_utc"]=_now();save()
        log.warning("Strata checkpoint sequence %s: %s",report["status"],path)
    return path,report

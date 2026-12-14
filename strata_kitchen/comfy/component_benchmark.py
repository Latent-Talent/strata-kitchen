"""Next checkpoint gate: actual PLE hashes, packed dense weights, MTP experts."""
from datetime import datetime,timezone
import gc,logging,resource,traceback,uuid
from pathlib import Path
from time import perf_counter
import statistics
import numpy as np
import torch
from ..checkpoint import Checkpoint,pack_layer,check_gguf_decode
from ..checkpoint_rows import PhysicalRows,decode_rows
from ..ple import PLEHash
from ..dense32 import PackedDense,dense_out
from ..q81 import q81_out,dequantize_q81,quantize_reference,q81_workspace,q81_moe_out,staged_reference
from ..routed import grouped_out,dense_reference,check_parity
from ..ops import load_extension
from .model_bank import PackedExpertBank
from .checkpoint_sequence import host_available,routed_input,GIB,MIB
from .qualification import _write_report,_memory,_library,_revision,_now,ROOT
from .probe import _pending,_check_pending,_snapshot
from .headless import _unload

log=logging.getLogger(__name__)
STAGES=("inventory","ple_hash_and_ram","dense_projections","mtp_experts","cleanup")

def timed(fn,device,iterations,repeats,check):
    samples=[]
    fn();torch.cuda.synchronize(device)
    for _ in range(repeats):
        check()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start=perf_counter();a.record()
        for i in range(iterations):fn()
        b.record();b.synchronize()
        samples.append({"wall_us":(perf_counter()-start)*1e6/iterations,"stream_us":a.elapsed_time(b)*1000/iterations})
    return {k:statistics.median(s[k] for s in samples) for k in samples[0]}|{"samples":samples}

def faults():
    u=resource.getrusage(resource.RUSAGE_SELF)
    return {"minor":u.ru_minflt,"major":u.ru_majflt}

def ple_test(ckpt,device,check,save,report):
    from gguf.quants import dequantize as oracle
    t=ckpt.tensors["per_layer_token_embd.weight"]
    table=PhysicalRows(t)
    h=PLEHash.from_checkpoint(ckpt,table.rows)
    vocab=int(ckpt.tensors["token_embd.weight"].shape[1])
    rng=np.random.default_rng(502)
    tokens=rng.integers(0,vocab,size=512,dtype=np.int64).tolist()
    tokens[7]=h.eos
    indices=h.indices(tokens)
    # Batch splitting must retain text history and reproduce every row.
    split=17
    assert np.array_equal(indices,np.concatenate((h.indices(tokens[:split]),h.indices(tokens[split:],tokens[:split]))))
    report.update(rows=table.rows,cols=table.cols,table_bytes=table.raw.nbytes,ngram=h.ngram,heads=h.heads,
                  eos=h.eos,hash_split_parity=True,cases=[])
    original=table.raw
    def lookup(source,ids):
        start=perf_counter();before=faults()
        # Bounded batches to avoid a huge indexed copy for long sequences.
        blocks=[np.ascontiguousarray(source[ids[i:i+4096]]) for i in range(0,len(ids),4096)]
        raw=torch.from_numpy(np.concatenate(blocks,axis=0) if len(blocks)>1 else blocks[0])
        gather=(perf_counter()-start)*1000
        after=faults()
        start=perf_counter();dense=decode_rows(raw,table.format);decode=(perf_counter()-start)*1000
        start=perf_counter();gpu=dense.to(device);torch.cuda.synchronize(device);transfer=(perf_counter()-start)*1000
        ref=torch.from_numpy(np.array(oracle(raw.numpy(),t.tensor_type),copy=True))
        torch.testing.assert_close(gpu.cpu(),ref,atol=1e-7,rtol=2e-6)
        return {"gather_ms":gather,"decode_ms":decode,"transfer_ms":transfer,
                "physical_rows":len(ids),"unique_rows":int(np.unique(ids).size),"major_faults":after["major"]-before["major"],
                "minor_faults":after["minor"]-before["minor"],"transferred_bytes":dense.nbytes},raw
    snapshots={}
    for count in (1,16,128,512):
        check()
        ids=indices[:count].reshape(-1)
        a,raw=lookup(original,ids)
        snapshots[count]=raw
        report["cases"].append({"tokens":count,"mapped_first":a})
        save()
    avail=host_available()
    if avail is None or avail<table.raw.nbytes+8*GIB:
        raise RuntimeError("Insufficient verified host RAM for owned PLE table + 8 GiB headroom")
    start=perf_counter()
    resident=np.empty_like(original)
    chunk=max(1,64*MIB//table.row_bytes)
    for lo in range(0,table.rows,chunk):
        check()
        hi=min(table.rows,lo+chunk)
        np.copyto(resident[lo:hi],original[lo:hi])
        if lo//chunk%32==0:
            log.warning("Strata PLE RAM copy %.2f / %.2f GiB",hi*table.row_bytes/GIB,table.raw.nbytes/GIB)
    report["resident_copy_seconds"]=perf_counter()-start
    report["host_available_after_copy"]=host_available()
    save()
    for item in report["cases"]:
        check()
        count=item["tokens"];ids=indices[:count].reshape(-1)
        samples=[]
        for _ in range(3):
            a,raw=lookup(resident,ids)
            if not torch.equal(raw,snapshots[count]):raise RuntimeError("RAM PLE copy changed sampled rows")
            samples.append(a)
        item["ram_samples"]=samples
        item["ram_median_gather_ms"]=statistics.median(a["gather_ms"] for a in samples)
        item["mapped_vs_ram_sample_ratio"]=item["mapped_first"]["gather_ms"]/max(item["ram_median_gather_ms"],1e-9)
        save()
    del resident,snapshots
    report["status"]="passed"

def owner_for(module):
    class Owner(torch.nn.Module):
        def __init__(self):
            super().__init__();self.device=torch.device("cpu");self.component=module
        def get_dtype(self):return torch.uint8
    return Owner()

def dense_test(ckpt,device,mm,mp,ops,pending,iterations,repeats,check,save,record):
    from gguf.quants import dequantize as oracle
    names=["output.weight","blk.0.attn_qkv_gate.weight","blk.0.ffn_down_shexp.weight",
           "blk.3.attn_q.weight","blk.3.attn_output.weight","blk.0.hc_attn_down_inject.weight",
           f"blk.{ckpt.block_count}.nextn.eh_proj.weight"]
    for name in names:
        check()
        if name not in ckpt.tensors:raise RuntimeError("Missing required projection "+name)
        t=ckpt.tensors[name];table=PhysicalRows(t)
        item={"name":name,"format":table.format,"rows":table.rows,"cols":table.cols,"bytes":table.raw.nbytes,"cases":[]}
        record.append(item);save()
        cpu=torch.from_numpy(np.array(table.raw,copy=True))
        mod=PackedDense(cpu,table.cols,table.format)
        owner=owner_for(mod);patcher=mp.CoreModelPatcher(owner,device,torch.device("cpu"))
        if not patcher.is_dynamic():raise RuntimeError("Expected dynamic packed projection owner")
        try:
            mm.load_models_gpu([patcher],memory_required=256*MIB)
            indices=sorted(set(np.linspace(0,table.rows-1,num=min(33,table.rows),dtype=np.int64).tolist()))
            sample_raw=table.gather(indices)
            dense=torch.from_numpy(np.array(oracle(sample_raw.numpy(),t.tensor_type),copy=True)).double()
            for tokens in (1,4,16):
                check()
                x=torch.randn(tokens,table.cols,generator=torch.Generator().manual_seed(777+tokens))*0.1
                a=x.to(device)
                out=torch.empty(tokens,table.rows,device=device)
                q=torch.empty(tokens,table.cols//32*36,dtype=torch.uint8,device=device)
                q81_out(a,q)
                if not torch.equal(q.cpu(),quantize_reference(x)):raise RuntimeError("Dense Q8_1 byte parity failed")
                qa=dequantize_q81(q.cpu()).double()
                # Sample complete outputs from full matrix (no full dense expansion).
                times={};errs={};it=min(iterations,5 if table.rows>65536 else 20)
                with ops.CastBiasWeightContext(mod.bank,input=None,dtype=torch.uint8,device=device,bias_dtype=torch.uint8,offloadable=True) as (weight,bias):
                    if bias is not None or weight.device!=device:raise RuntimeError("Invalid dense lease")
                    if not torch.equal(weight[indices].cpu(),sample_raw):raise RuntimeError("Native dense bytes changed")
                    fp=None
                    for mode,codes,refx in (("fp32",None,x.double()),("q81",q,qa)):
                        def fn():dense_out(weight,a,out,table.format,codes)
                        fn()
                        actual=out[:,indices].cpu().double();ref=refx@dense.t()
                        bound=refx.abs()@dense.abs().t()
                        err=(actual-ref).abs()
                        if not torch.all(err<=2e-5*bound+1e-5) or not torch.isfinite(out).all():
                            raise RuntimeError("Full packed dense projection sampled parity failed")
                        errs[mode]={"max_sample_error":err.max().item()}
                        if fp is None:fp=out.clone()
                        else:errs[mode]["activation_delta"]=((out-fp).abs().amax(-1)/fp.abs().amax(-1).clamp_min(1e-8)).max().item()
                        times[mode]=timed(fn,device,it,repeats,check)
                    del fn,weight
                torch.cuda.synchronize(device);_check_pending(mm,pending)
                # The model-facing API includes the real lease and quantization.
                refout=mod(a,False)
                qout=mod(a,True)
                errs["fp32"]["module_error"]=check_parity(refout,fp)
                errs["q81"]["module_error"]=check_parity(qout,out)
                times["module_fp32"]=timed(lambda:mod(a,False),device,it,repeats,check)
                times["module_q81"]=timed(lambda:mod(a,True),device,it,repeats,check)
                _check_pending(mm,pending)
                item["cases"].append({"tokens":tokens,"iterations":it,"timings":times,"errors":errs})
                save();del a,out,q,fp,refout,qout
            resident=_snapshot(patcher,device)
            freed=patcher.partially_unload(patcher.offload_device,resident["native_loaded_bytes"])
            torch.cuda.synchronize(device)
            item.update(resident=resident,reclaimed_bytes=int(freed),after_unload=_snapshot(patcher,device))
            if not freed or item["after_unload"]["native_loaded_bytes"]!=0:raise RuntimeError("Dense lease reclamation failed")
        finally:_unload(mm,patcher,device)
        _check_pending(mm,pending);item["status"]="passed";save()
        log.warning("Strata dense projection qualified: %s",name)
        del mod,owner,patcher,cpu

def mtp_test(ckpt,device,mm,mp,ops,pending,iterations,repeats,include_fused,check,save,record):
    for index in range(ckpt.block_count,ckpt.total_block_count):
        check()
        spec,cpu,router,digest=pack_layer(ckpt.tensors,index)
        item={"layer":index,"format_gate_up":spec.gate_up_format,"format_down":spec.down_format,
              "packed_bytes":cpu.nbytes,"sha256":digest,"oracle":check_gguf_decode(ckpt.tensors,index,cpu,spec),"cases":[]}
        record.append(item);save()
        mod=PackedExpertBank(spec,cpu);owner=owner_for(mod)
        patcher=mp.CoreModelPatcher(owner,device,torch.device("cpu"))
        try:
            mm.load_models_gpu([patcher],memory_required=256*MIB)
            for t in (1,4,16,64):
                check();host,dev=routed_input(router,t,ckpt.top_k,1290+t,device)
                x,ids,scores=dev
                plan,mid,parts,out,xq,hq=q81_workspace(spec,t,ckpt.top_k,device)
                ref,refparts=dense_reference(cpu,spec,host[0][:1],host[1][:1],host[2][:1])
                errors={};times={}
                modes=["fp32","group32"]+(["fused8","fused16"] if include_fused else [])
                with ops.CastBiasWeightContext(mod.bank,input=None,dtype=torch.uint8,device=device,bias_dtype=torch.uint8,offloadable=True) as (weight,bias):
                    if bias is not None or weight.device!=device:raise RuntimeError("Invalid MTP expert lease")
                    for mode in modes:
                        if mode=="fp32":
                            grouped_out(weight,spec,x,ids,scores,plan,mid,parts,out,tile=1 if t==1 else 4)
                            errors[mode]={"out":check_parity(out[:1],ref),"parts":check_parity(parts[:1],refparts)}
                        else:
                            q81_moe_out(weight,spec,x,ids,scores,plan,mid,parts,out,xq,hq,group32=True,
                                        fused_subwarp={"group32":0,"fused8":8,"fused16":16}[mode])
                            xc,hc=xq.cpu(),hq.cpu()
                            if not torch.equal(xc,quantize_reference(host[0])) or not torch.equal(hc,quantize_reference(mid.reshape(-1,spec.intermediate).cpu())):
                                raise RuntimeError("MTP expert activation parity failed")
                            m,p,y=staged_reference(cpu,spec,xc[:1],hc[:ckpt.top_k],host[1][:1],host[2][:1])
                            errors[mode]={"mid":check_parity(mid[:1],m),"parts":check_parity(parts[:1],p),"out":check_parity(out[:1],y)}
                    del weight
                torch.cuda.synchronize(device);_check_pending(mm,pending)
                for mode in modes:
                    mod.mode=mode
                    times[mode]=timed(lambda:mod(*dev),device,min(iterations,20),repeats,check)
                    _check_pending(mm,pending)
                item["cases"].append({"tokens":t,"errors":errors,"module_timings":times});save()
                del dev,x,ids,scores,plan,mid,parts,out,xq,hq
            resident=_snapshot(patcher,device)
            freed=patcher.partially_unload(patcher.offload_device,resident["native_loaded_bytes"])
            torch.cuda.synchronize(device)
            item.update(resident=resident,reclaimed_bytes=int(freed),after_unload=_snapshot(patcher,device))
            if not freed or item["after_unload"]["native_loaded_bytes"]!=0:raise RuntimeError("MTP expert reclamation failed")
        finally:_unload(mm,patcher,device)
        _check_pending(mm,pending);item["status"]="passed";save()
        del mod,owner,patcher,cpu,router

@torch.no_grad()
def run_components(output_dir,model_path,iterations=50,repeats=3,include_fused=False,progress=None):
    import comfy.ops as ops
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    import comfy.memory_management as memory
    directory=Path(output_dir)/"strata-kitchen";directory.mkdir(parents=True,exist_ok=True)
    path=directory/("checkpoint-components-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]+".json")
    report={"schema":"strata-kitchen-checkpoint-components-v1","status":"running","started_utc":_now(),
            "scope":"real GGUF PLE text hash and physical lookup, full packed projection matrices, MTP expert module; artificial inputs, not transformer generation",
            "settings":{"iterations":iterations,"repeats":repeats,"include_fused":include_fused},
            "environment":{"strata_commit":_revision(ROOT),"comfy_commit":_revision(Path(mm.__file__).resolve().parents[1]),
                           "torch":str(torch.__version__),"allocator":torch.cuda.get_allocator_backend()},
            "stages":[],"ple":{},"dense":[],"mtp":[]}
    def save():_write_report(path,report)
    def check():mm.throw_exception_if_processing_interrupted()
    current=None
    def stage(name):
        nonlocal current
        check();current={"name":name,"status":"running","started_utc":_now()}
        report["stages"].append(current);save()
        log.warning("Strata checkpoint components %s/%s: %s",len(report["stages"]),len(STAGES),name)
    def done():
        current.update(status="passed",finished_utc=_now());save()
        if progress:progress(len(report["stages"]))
    save()
    try:
        stage("inventory")
        if not 1<=iterations<=200 or not 1<=repeats<=5:raise ValueError("Invalid settings")
        device=torch.device(mm.get_torch_device())
        if device.type!="cuda" or torch.cuda.get_device_capability(device)!=(8,9) or not memory.aimdo_enabled or mp.CoreModelPatcher is not mp.ModelPatcherDynamic:
            raise RuntimeError("Requires SM89 native AIMDO")
        if mm.loaded_models() or getattr(mm,"PENDING_VBAR_CASTS",{}):raise RuntimeError("Use a freshly restarted idle ComfyUI")
        library,digest=_library();load_extension(library)
        report["environment"].update(gpu=torch.cuda.get_device_name(device),extension_sha256=digest)
        report["before"]=_memory(torch,device,mm)
        if report["before"]["driver_free_bytes"]<4*GIB:raise RuntimeError("Need at least 4 GiB free VRAM for component tests")
        pending=_pending(mm);ckpt=Checkpoint(model_path)
        report["inventory"]=ckpt.inventory()
        if ckpt.architecture!="qwen4exp" or not ckpt.nextn_predict_layers:raise RuntimeError("Expected qwen4exp with appended MTP block")
        done()
        stage("ple_hash_and_ram");ple_test(ckpt,device,check,save,report["ple"]);done()
        stage("dense_projections");dense_test(ckpt,device,mm,mp,ops,pending,iterations,repeats,check,save,report["dense"]);done()
        stage("mtp_experts");mtp_test(ckpt,device,mm,mp,ops,pending,iterations,repeats,include_fused,check,save,report["mtp"]);done()
        stage("cleanup")
        del ckpt;gc.collect();torch.cuda.synchronize(device);_check_pending(mm,pending)
        report["after"]=_memory(torch,device,mm)
        if report["after"]["loaded_model_count"] or report["after"]["pending_vbar_casts"]:raise RuntimeError("Native component cleanup incomplete")
        report["status"]="passed";done()
    except Exception as exc:
        report.update(status="failed",error=str(exc),traceback=traceback.format_exc())
        if current:current.update(status="failed",error=str(exc),finished_utc=_now())
        log.exception("Strata checkpoint components failed")
    except BaseException:
        report.update(status="interrupted",traceback=traceback.format_exc())
        if current:current.update(status="interrupted",finished_utc=_now())
        raise
    finally:
        report["finished_utc"]=_now();save()
        log.warning("Strata checkpoint components %s: %s",report["status"],path)
    return path,report

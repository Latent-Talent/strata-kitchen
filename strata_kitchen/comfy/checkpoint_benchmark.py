"""Real checkpoint weight benchmark under the running native memory manager."""
from datetime import datetime,timezone
import logging
from pathlib import Path
from time import perf_counter
import traceback,uuid
import torch

from ..checkpoint import Checkpoint,pack_layer,check_gguf_decode
from ..routed import grouped_out,check_parity,dense_reference
from ..q81 import q81_workspace,q81_moe_out,staged_reference,quantize_reference
from ..ops import load_extension
from .model_bank import PackedExpertBank
from .qualification import _write_report,_memory,_library,_revision,_now,ROOT
from .probe import _pending,_check_pending,_snapshot
from .headless import _unload

log=logging.getLogger(__name__)

def timing(fn,device,iterations,repeats):
    import statistics
    for _ in range(5):fn()
    torch.cuda.synchronize(device)
    samples=[]
    for _ in range(repeats):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        before=perf_counter();start.record()
        for _ in range(iterations):fn()
        end.record();end.synchronize()
        samples.append({"stream_us":start.elapsed_time(end)*1000/iterations,
                        "wall_us":(perf_counter()-before)*1e6/iterations})
    return {key:statistics.median(s[key] for s in samples) for key in samples[0]}|{"samples":samples}

@torch.no_grad()
def run_checkpoint(output_dir,model_path,layers="auto",iterations=50,repeats=3,include_fused=False):
    import comfy.ops as ops
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    import comfy.memory_management as memory
    directory=Path(output_dir)/"strata-kitchen";directory.mkdir(parents=True,exist_ok=True)
    path=directory/("checkpoint-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]+".json")
    report={"schema":"strata-kitchen-checkpoint-v1","status":"running","started_utc":_now(),
            "scope":"actual checkpoint routed expert weights and router, synthetic hidden states; not full-model generation or MTP",
            "settings":{"layers":layers,"iterations":iterations,"repeats":repeats,"include_fused":include_fused},
            "environment":{"strata_commit":_revision(ROOT),"comfy_commit":_revision(Path(mm.__file__).resolve().parents[1]),
                           "torch":str(torch.__version__),"allocator":torch.cuda.get_allocator_backend()},
            "layers":[]}
    def save():_write_report(path,report)
    save()
    try:
        if not 1<=iterations<=200 or not 1<=repeats<=5:raise ValueError("Invalid benchmark settings")
        device=torch.device(mm.get_torch_device())
        if device.type!="cuda" or torch.cuda.get_device_capability(device)!=(8,9) or not memory.aimdo_enabled or mp.CoreModelPatcher is not mp.ModelPatcherDynamic:
            raise RuntimeError("Requires SM89 and native dynamic AIMDO")
        if getattr(mm,"PENDING_VBAR_CASTS",{}):raise RuntimeError("Outstanding native casts; use idle workflow")
        library,digest=_library();load_extension(library)
        report["environment"].update(gpu=torch.cuda.get_device_name(device),extension_sha256=digest)
        report["before"]=_memory(torch,device,mm)
        header_start=perf_counter()
        ckpt=Checkpoint(model_path)
        report["inventory_seconds"]=perf_counter()-header_start
        report["inventory"]=ckpt.inventory()
        selected=ckpt.select(layers)
        report["selected_layers"]=selected;save()
        if not selected:raise RuntimeError("No supported base-layer expert banks in this checkpoint")
        pending=_pending(mm)
        for index in selected:
            mm.throw_exception_if_processing_interrupted()
            start=perf_counter()
            spec,cpu,router,digest=pack_layer(ckpt.tensors,index)
            item={"layer":index,"bank_bytes":cpu.nbytes,"sha256":digest,"cpu_pack_s":perf_counter()-start,"cases":[]}
            report["layers"].append(item);save()
            item["gguf_decode_oracle"]=check_gguf_decode(ckpt.tensors,index,cpu,spec);save()
            class Owner(torch.nn.Module):
                def __init__(self):
                    super().__init__();self.device=torch.device("cpu")
                    self.experts=PackedExpertBank(spec,cpu)
                def get_dtype(self):return torch.uint8
            model=Owner()
            patcher=mp.CoreModelPatcher(model,device,torch.device("cpu"))
            try:
                admission_start=perf_counter()
                mm.load_models_gpu([patcher],memory_required=128*1024**2)
                torch.cuda.synchronize(device)
                item["admission_seconds"]=perf_counter()-admission_start
                k=ckpt.top_k
                if k>spec.experts:raise ValueError("Invalid model top_k")
                for t in (1,4,16,64):
                    mm.throw_exception_if_processing_interrupted()
                    # Actual router, deterministic unit-RMS artificial input.
                    x=torch.randn(t,spec.hidden,generator=torch.Generator().manual_seed(1000+index+t))
                    x=x/x.square().mean(-1,keepdim=True).sqrt()
                    prob=(x@router.t()).softmax(-1)
                    scores,ids=prob.topk(k,dim=-1);scores=scores/scores.sum(-1,keepdim=True)
                    a,i,w=(v.to(device) for v in (x,ids,scores))
                    plan,mid,parts,out,xq,hq=q81_workspace(spec,t,k,device)
                    # One native bank lease per timed batch; admission excluded from hot kernel timings.
                    lease_start=perf_counter()
                    with ops.CastBiasWeightContext(model.experts.bank,input=None,dtype=torch.uint8,device=device,bias_dtype=torch.uint8,offloadable=True) as (weight,bias):
                        if bias is not None or weight.device!=device:raise RuntimeError("Invalid native lease")
                        torch.cuda.synchronize(device)
                        acquire_ms=(perf_counter()-lease_start)*1000
                        if t==1 and not torch.equal(weight.cpu(),cpu):raise RuntimeError("Native bank bytes changed")
                        def fp(tile):grouped_out(weight,spec,a,i,w,plan,mid,parts,out,tile=tile)
                        def q(tile,sub=0):q81_moe_out(weight,spec,a,i,w,plan,mid,parts,out,xq,hq,tile=tile,group32=True,fused_subwarp=sub)
                        variants=[("fp32_1",lambda:fp(1)),("fp32_4",lambda:fp(4)),("group32_1",lambda:q(1)),("group32_4",lambda:q(4))]
                        if include_fused:variants.extend([("fused8_4",lambda:q(4,8)),("fused16_4",lambda:q(4,16))])
                        expected,ep=dense_reference(cpu,spec,x[:1],ids[:1],scores[:1])
                        fp(1);fp_out=out.clone()
                        errors={};times={}
                        for name,fn in variants:
                            fn()
                            if name.startswith("fp32"):
                                errors[name]={"output":check_parity(out[:1],expected),"parts":check_parity(parts[:1],ep)}
                            else:
                                xc,hc=xq.cpu(),hq.cpu()
                                m,p,y=staged_reference(cpu,spec,xc[:1],hc[:k],ids[:1],scores[:1])
                                errors[name]={"mid":check_parity(mid[:1],m),"parts":check_parity(parts[:1],p),
                                    "output":check_parity(out[:1],y),
                                    "input_byte_differences":int((xc!=quantize_reference(x)).sum()),
                                    "mid_byte_differences":int((hc!=quantize_reference(mid.reshape(-1,spec.intermediate).cpu())).sum()),
                                    "activation_delta":((out-fp_out).abs().amax(-1)/fp_out.abs().amax(-1).clamp_min(1e-8)).max().item()}
                                if errors[name]["input_byte_differences"] or errors[name]["mid_byte_differences"]:raise RuntimeError("Activation byte parity failed: "+name)
                            times[name]=timing(fn,device,iterations,repeats)
                        del weight
                    torch.cuda.synchronize(device);_check_pending(mm,pending)
                    # Exercise actual module interface and compare to the same FP32 kernel.
                    model.experts.mode="fp32"
                    module_out=model.experts(a,i,w)
                    module_error=check_parity(module_out,fp_out)
                    del module_out
                    torch.cuda.synchronize(device);_check_pending(mm,pending)
                    module_timing=timing(lambda:model.experts(a,i,w),device,min(iterations,20),repeats)
                    _check_pending(mm,pending)
                    item["cases"].append({"tokens":t,"top_k":k,"active_experts":int(ids.unique().numel()),
                                          "lease_acquire_ms":acquire_ms,"fp32_module_timing":module_timing,"module_iterations":min(iterations,20),
                                          "module_error":module_error,"timings":times,"errors":errors})
                    save()
                    del a,i,w,plan,mid,parts,out,xq,hq,fp_out
                resident=_snapshot(patcher,device)
                freed=patcher.partially_unload(patcher.offload_device,resident["native_loaded_bytes"])
                torch.cuda.synchronize(device)
                item.update(resident=resident,reclaimed_bytes=int(freed),after_unload=_snapshot(patcher,device))
                if not freed or item["after_unload"]["native_loaded_bytes"]!=0:
                    raise RuntimeError("Native bank reclamation incomplete")
            finally:
                _unload(mm,patcher,device)
            _check_pending(mm,pending)
            item["final"]=_snapshot(patcher,device)
            item["status"]="passed";save()
            del model,patcher,cpu,router
        report["after"]=_memory(torch,device,mm)
        report["status"]="passed"
    except Exception as exc:
        report.update(status="failed",error=str(exc),traceback=traceback.format_exc())
        log.exception("Strata checkpoint benchmark failed")
    except BaseException:
        report.update(status="interrupted",traceback=traceback.format_exc());raise
    finally:
        report["finished_utc"]=_now();save()
        log.warning("Strata checkpoint benchmark %s: %s",report["status"],path)
    return path,report

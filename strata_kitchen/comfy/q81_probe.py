"""Native lease qualification for one mixed-format expert bank."""
import torch

from ..routed import ExpertSpec,make_bank,inputs,check_parity
from ..q81 import q81_workspace,q81_moe_out,staged_reference,quantize_reference
from .probe import _pending,_check_pending,_snapshot
from .headless import _unload


@torch.no_grad()
def run_q81_probe(cycles):
    import comfy.ops as ops
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    device=torch.device(mm.get_torch_device())
    pending=_pending(mm)
    # Full 256-expert geometry; only selected experts are decoded by the CPU oracle.
    spec=ExpertSpec(256,2048,512,"IQ3_S","Q4_K")
    cpu=make_bank(spec,303)
    x,ids,scores=inputs(spec,4,8,pattern="spread")
    a,i,w=(v.to(device) for v in (x,ids,scores))
    plan,mid,parts,out,xq,hq=q81_workspace(spec,4,8,device)
    class Bank(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device=torch.device("cpu")
            self.bank=ops.manual_cast.Linear(spec.stride,spec.experts,bias=False,
                                            device="cpu",dtype=torch.uint8)
            self.bank.weight=torch.nn.Parameter(cpu,requires_grad=False)
        def get_dtype(self):
            return torch.uint8
    model=Bank()
    patcher=mp.CoreModelPatcher(model,device,torch.device("cpu"))
    records=[]
    try:
        if not patcher.is_dynamic():
            raise RuntimeError("Expected dynamic native patcher")
        for cycle in range(cycles):
            mm.throw_exception_if_processing_interrupted()
            mm.load_models_gpu([patcher],memory_required=sum(v.nbytes for v in (a,i,w,plan,mid,parts,out,xq,hq)))
            with ops.CastBiasWeightContext(model.bank,input=None,dtype=torch.uint8,device=device,
                                          bias_dtype=torch.uint8,offloadable=True) as (weight,bias):
                if bias is not None or weight is None or weight.device!=device:
                    raise RuntimeError("Invalid native expert lease")
                spec.validate(weight)
                if cycle==0 and not torch.equal(weight.cpu(),cpu):
                    raise RuntimeError("Native lease altered bytes")
                fused_subwarp=8 if cycle%2==0 else 16
                q81_moe_out(weight,spec,a,i,w,plan,mid,parts,out,xq,hq,group32=True,fused_subwarp=fused_subwarp)
                del weight
            # Synchronize only after releasing the native cast lease.
            torch.cuda.synchronize(device)
            _check_pending(mm,pending)
            xc,hc=xq.cpu(),hq.cpu()
            if not torch.equal(xc,quantize_reference(x)) or not torch.equal(hc,quantize_reference(mid.reshape(-1,spec.intermediate).cpu())):
                raise RuntimeError("Fused live activation code parity failed")
            m,p,y=staged_reference(cpu,spec,xc,hc,ids,scores)
            errors={"gate_up":check_parity(mid,m),"out":check_parity(out,y),"parts":check_parity(parts,p)}
            resident=_snapshot(patcher,device)
            freed=patcher.partially_unload(patcher.offload_device,resident["native_loaded_bytes"]) if resident["native_loaded_bytes"] else 0
            torch.cuda.synchronize(device)
            after=_snapshot(patcher,device)
            records.append({"cycle":cycle+1,"fused_subwarp":fused_subwarp,"normalized_max_error":errors,"activation_byte_parity":True,
                            "vbar_present":hasattr(model.bank,"_v"),"after_cast":resident,
                            "native_reported_freed_bytes":int(freed),"after_unload":after})
    finally:
        _unload(mm,patcher,device)
    _check_pending(mm,pending)
    final=_snapshot(patcher,device)
    passed=(pending is not None and final["native_loaded_bytes"]==0 and all(
        c["vbar_present"] and c["native_reported_freed_bytes"]>0 and
        c["after_unload"]["native_loaded_bytes"]<c["after_cast"]["native_loaded_bytes"] for c in records))
    return {"status":"passed" if passed else "inconclusive",
            "scope":"synthetic combined expert bank, single native cast lease, fused gate/up SwiGLU Q8_1 DP4A MoE",
            "experts":spec.experts,"hidden":spec.hidden,"intermediate":spec.intermediate,
            "gate_up_format":spec.gate_up_format,"down_format":spec.down_format,
            "packed_bytes":cpu.nbytes,"cycles":records,"final":final}

"""Opt-in routed expert module with native cast ownership, no global hooks."""
import torch
from ..routed import grouped_out,workspace
from ..q81 import q81_workspace,q81_moe_out

class PackedExpertBank(torch.nn.Module):
    """Qwen4Experts.forward-compatible routed-only interface.

    Install only in an explicitly constructed model. The parent must own
    admission, router/shared expert, and lifecycle. No LoRA/PK conversion.
    """
    def __init__(self,spec,raw,mode="fp32"):
        super().__init__()
        import comfy.ops as ops
        spec.validate(raw)
        if raw.device.type!="cpu" or mode not in ("fp32","group32","fused8","fused16"):
            raise ValueError("Invalid packed expert initialization")
        self.spec=spec
        self.mode=mode
        self.num_experts=spec.experts
        self.bank=ops.manual_cast.Linear(spec.stride,spec.experts,bias=False,device="cpu",dtype=torch.uint8)
        self.bank.weight=torch.nn.Parameter(raw,requires_grad=False)

    @torch.no_grad()
    def forward(self,x,topk_idx,topk_weight):
        import comfy.ops as ops
        spec=self.spec
        if x.ndim!=2 or x.shape[1]!=spec.hidden or topk_idx.ndim!=2 or topk_idx.shape!=topk_weight.shape or topk_idx.shape[0]!=x.shape[0]:
            raise ValueError("Invalid routed input")
        if not x.is_cuda or not 1<=topk_idx.shape[1]<=15 or not x.shape[0]:
            raise ValueError("Expected nonempty CUDA routed input")
        t,k=topk_idx.shape
        result=torch.empty_like(x)
        with ops.CastBiasWeightContext(self.bank,input=None,dtype=torch.uint8,device=x.device,
                                       bias_dtype=torch.uint8,offloadable=True) as (weight,bias):
            if bias is not None or weight.device!=x.device:
                raise RuntimeError("Invalid native packed lease")
            for lo in range(0,t,4096//k):
                hi=min(t,lo+4096//k)
                a=x[lo:hi].float().contiguous()
                ids=topk_idx[lo:hi].to(device=x.device,dtype=torch.int64).contiguous()
                scores=topk_weight[lo:hi].float().contiguous()
                if self.mode=="fp32":
                    plan,mid,parts,out=workspace(spec,hi-lo,k,x.device)
                    grouped_out(weight,spec,a,ids,scores,plan,mid,parts,out,tile=1 if hi-lo==1 else 4)
                else:
                    plan,mid,parts,out,xq,hq=q81_workspace(spec,hi-lo,k,x.device)
                    q81_moe_out(weight,spec,a,ids,scores,plan,mid,parts,out,xq,hq,group32=True,
                                fused_subwarp={"group32":0,"fused8":8,"fused16":16}[self.mode])
                result[lo:hi].copy_(out)
            del weight
        return result

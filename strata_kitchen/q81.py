"""Q8_1 activation ABI and Strata-inspired DP4A expert execution."""
import torch
from .packed import BLOCK_BYTES
from .ops import extension_available
from .routed import workspace


def quantize_reference(x):
    """IEEE FP32 division, round away from zero, finite half scale and sum.
    The sum follows the warp XOR tree used by Strata q8_1_store.
    """
    if x.dtype!=torch.float32 or x.ndim!=2 or x.shape[0]<1 or x.shape[1]<32 or x.shape[1]%32:
        raise ValueError("Expected FP32 rows divisible by 32")
    b=x.reshape(x.shape[0],-1,32)
    finite=torch.isfinite(b).all(-1,keepdim=True)
    a=b.abs().amax(-1,keepdim=True)
    d=(a/torch.full_like(a,127.)).clamp(max=65504)
    v=b/torch.where(d>0,d,1)
    a0=v.abs().floor()
    q=(a0+(v.abs()-a0>=0.5).to(v.dtype))*v.sign()
    q=torch.where(finite&(d>0),q.clamp(-127,127),0).to(torch.int8)
    s=b
    idx=torch.arange(32,device=x.device)
    for o in (16,8,4,2,1):
        s=s+s.index_select(-1,idx^o)
    ds=torch.cat((d,s[...,:1].clamp(-65504,65504)),-1)
    ds=torch.where(finite,ds,float("nan")).half().contiguous().view(torch.uint8)
    return torch.cat((ds,q.contiguous().view(torch.uint8)),-1).reshape(x.shape[0],-1).contiguous()


def dequantize_q81(q):
    if q.dtype!=torch.uint8 or q.ndim!=2 or q.shape[1]%36:
        raise ValueError("Invalid Q8_1 block")
    b=q.reshape(q.shape[0],-1,36)
    d=b[...,:2].contiguous().view(torch.float16).float()
    return (d*b[...,4:].contiguous().view(torch.int8).float()).reshape(q.shape[0],-1)


def q81_workspace(spec,t,k,device):
    return (*workspace(spec,t,k,device),
            torch.empty(t,spec.hidden//32*36,dtype=torch.uint8,device=device),
            torch.empty(t*k,spec.intermediate//32*36,dtype=torch.uint8,device=device))


def q81_out(x,q):
    if not extension_available("q81_out"):
        raise RuntimeError("Q8_1 extension unavailable")
    torch.ops.strata_kitchen.q81_out(x,q)
    return q


def q81_moe_out(raw,spec,x,ids,scores,plan,mid,parts,out,xq,hq,*,tile=None,group32=False,fused_subwarp=0,tiled=False,prequantized=False):
    spec.validate(raw)
    if tile is None:tile=1 if x.shape[0]==1 else 4
    if not extension_available("packed_q81_moe_out"):
        raise RuntimeError("Q8_1 expert extension unavailable")
    torch.ops.strata_kitchen.packed_q81_moe_out(raw,x,ids,scores,plan,mid,parts,out,xq,hq,
        tuple(BLOCK_BYTES).index(spec.gate_up_format),tuple(BLOCK_BYTES).index(spec.down_format),tile,group32,fused_subwarp,tiled,prequantized)
    return out


def staged_reference(raw,spec,xq,hq,ids,scores):
    """Independent FP64 CPU dot oracle on the actual Q8_1 code images.
    Checks the gate/up intermediate and the down projection independently;
    does not hide code-boundary rounding behind an FP32-only comparison.
    """
    from .packed import dequantize
    a=dequantize_q81(xq).double()
    h=dequantize_q81(hq).double()
    mid=torch.empty(*ids.shape,spec.intermediate,dtype=torch.float64)
    parts=torch.empty(*ids.shape,spec.hidden,dtype=torch.float64)
    cache={}
    for t in range(ids.shape[0]):
        for k in range(ids.shape[1]):
            e=int(ids[t,k])
            if e not in cache:
                gu,dn=spec.matrices(raw,e)
                cache[e]=(dequantize(gu,spec.gu).double(),dequantize(dn,spec.down).double())
            gu,dn=cache[e]
            g,u=(gu@a[t]).chunk(2)
            mid[t,k]=torch.nn.functional.silu(g)*u
            parts[t,k]=dn@h[t*ids.shape[1]+k]
    return mid,parts,(parts*scores.double()[...,None]).sum(1)

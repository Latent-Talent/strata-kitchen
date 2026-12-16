"""Strata NativeExpertLayout-compatible raw GGML expert bank and grouped adapter.

FP32 activations in this experiment, not Strata's Q8_1 numerical contract.
One packed bank, no independent memory owner. Source references in PHASE_4.md.
"""
from dataclasses import dataclass
import torch
from .packed import BLOCK_BYTES, PackedSpec, synthetic, dequantize, packed_gemv_out
from .ops import _overlaps, extension_available, moe_combine_out


@dataclass(frozen=True)
class ExpertSpec:
    experts: int
    hidden: int
    intermediate: int
    gate_up_format: str
    down_format: str

    def __post_init__(self):
        if type(self.experts) is not int or not 1 <= self.experts <= 256:
            raise ValueError("Invalid expert count")
        if type(self.hidden) is not int or type(self.intermediate) is not int:
            raise ValueError("Invalid projection dimensions")
        PackedSpec(self.gate_up_format, 2*self.intermediate, self.hidden)
        PackedSpec(self.down_format, self.hidden, self.intermediate)
        if self.hidden > 65536 or self.intermediate > 65536:
            raise ValueError("Unsupported projection dimensions")

    @property
    def gu(self):
        return PackedSpec(self.gate_up_format, 2*self.intermediate, self.hidden)

    @property
    def down(self):
        return PackedSpec(self.down_format, self.hidden, self.intermediate)

    @property
    def up_offset(self):
        return self.intermediate*self.gu.row_bytes

    @property
    def down_offset(self):
        return 2*self.up_offset

    @property
    def stride(self):
        return self.down_offset+self.down.rows*self.down.row_bytes

    def validate(self, raw):
        if not isinstance(raw,torch.Tensor) or raw.dtype!=torch.uint8 or raw.shape!=(self.experts,self.stride) or not raw.is_contiguous() or raw.layout!=torch.strided or raw.device.type not in ("cpu","cuda"):
            raise ValueError("Invalid packed expert blob")

    def matrices(self,raw,e):
        self.validate(raw)
        if not 0<=e<self.experts:
            raise ValueError("Invalid expert")
        return (raw[e,:self.down_offset].view(self.gu.rows,self.gu.row_bytes),
                raw[e,self.down_offset:].view(self.down.rows,self.down.row_bytes))


def make_bank(spec,seed=90):
    """Synthetic source blocks; concatenate without altering bytes."""
    raw=torch.empty(spec.experts,spec.stride,dtype=torch.uint8)
    for e in range(spec.experts):
        gu,down=spec.matrices(raw,e)
        gu.copy_(synthetic(spec.gu,seed+2*e))
        down.copy_(synthetic(spec.down,seed+2*e+1))
    return raw


def workspace(spec,t,k,device):
    if not 1<=t or not 1<=k<=15 or t*k>4096:
        raise ValueError("Invalid route count")
    return (torch.empty(2*spec.experts+2+t*k,device=device,dtype=torch.int32),
            torch.empty(t,k,spec.intermediate,device=device,dtype=torch.float32),
            torch.empty(t,k,spec.hidden,device=device,dtype=torch.float32),
            torch.empty(t,spec.hidden,device=device,dtype=torch.float32))


def grouped_out(raw,spec,x,ids,scores,plan,mid,parts,out,*,tile=4,tiled=False):
    """Device compact grouping, two projection kernels, ordered reduction.

    Invalid device IDs yield NaN for the token without dereferencing the
    missing entry. IDs and scores can change on graph replay; plan is rebuilt.
    Caller owns all buffers, stream lifetimes and any native cast lease.
    """
    spec.validate(raw)
    if x.ndim!=2 or ids.ndim!=2 or ids.shape[0]!=x.shape[0] or x.shape[1]!=spec.hidden:
        raise ValueError("Invalid routed geometry")
    t,k=ids.shape
    if not t or not 1<=k<=15 or t*k>4096 or scores.shape!=ids.shape or plan.shape!=(2*spec.experts+2+t*k,) or mid.shape!=(t,k,spec.intermediate) or parts.shape!=(t,k,spec.hidden) or out.shape!=(t,spec.hidden) or tile not in (1,4):
        raise ValueError("Invalid routed geometry or tile")
    for tensor,dtype in ((x,torch.float32),(ids,torch.int64),(scores,torch.float32),(plan,torch.int32),(mid,torch.float32),(parts,torch.float32),(out,torch.float32)):
        if tensor.dtype!=dtype or tensor.device!=raw.device or not tensor.is_contiguous() or tensor.layout!=torch.strided or tensor.requires_grad or tensor.is_neg() or tensor.is_conj():
            raise ValueError("Invalid routed tensor")
    writable=(plan,mid,parts,out)
    if any(_overlaps(a,b) for a in writable for b in (raw,x,ids,scores)) or any(_overlaps(a,b) for i,a in enumerate(writable) for b in writable[i+1:]):
        raise ValueError("Writable tensor overlaps")
    if not raw.is_cuda or not extension_available("packed_grouped_moe_out"):
        raise RuntimeError("Grouped CUDA extension unavailable")
    torch.ops.strata_kitchen.packed_grouped_moe_out(raw,x,ids,scores,plan,mid,parts,out,
        tuple(BLOCK_BYTES).index(spec.gate_up_format),tuple(BLOCK_BYTES).index(spec.down_format),tile,tiled)
    return out


def host_plan(ids,experts):
    """Independent compact grouping reference, original destination order."""
    groups={}
    for i,e in enumerate(ids.flatten().tolist()):
        if 0<=e<experts:
            groups.setdefault(e,[]).append(i)
    keys=sorted(groups)
    starts=[0]
    entries=[]
    for e in keys:
        entries.extend(groups[e])
        starts.append(len(entries))
    return keys,starts,entries


def dense_reference(raw,spec,x,ids,scores):
    """FP64 CPU reference for selected experts only."""
    spec.validate(raw)
    if any(t.is_cuda for t in (raw,x,ids,scores)):
        raise ValueError("CPU reference only")
    cache={}
    result=torch.zeros(x.shape,dtype=torch.float64)
    parts=torch.empty(*ids.shape,spec.hidden,dtype=torch.float64)
    for t in range(ids.shape[0]):
        for k in range(ids.shape[1]):
            e=int(ids[t,k])
            if e not in cache:
                gu,down=spec.matrices(raw,e)
                cache[e]=(dequantize(gu,spec.gu).double(),dequantize(down,spec.down).double())
            gu,down=cache[e]
            g,u=(gu@x[t].double()).chunk(2)
            parts[t,k]=down@(torch.nn.functional.silu(g)*u)
            result[t]+=parts[t,k]*scores[t,k].double()
    return result,parts


def sequential_out(raw,spec,x,host_ids,scores,mid,parts,out,gu_scratch):
    """Previous qualified same-bank kernels, one route at a time."""
    for t,row in enumerate(host_ids):
        for k,e in enumerate(row):
            gu,down=spec.matrices(raw,e)
            packed_gemv_out(gu,spec.gu,x[t:t+1],gu_scratch)
            g,u=gu_scratch.chunk(2,dim=1)
            mid[t,k].copy_((torch.nn.functional.silu(g)*u)[0])
            packed_gemv_out(down,spec.down,mid[t,k].view(1,-1),parts[t,k].view(1,-1))
    return moe_combine_out(parts,scores,out,backend="strata")


def inputs(spec,t,k,seed=53,pattern="spread"):
    g=torch.Generator().manual_seed(seed)
    x=torch.randn(t,spec.hidden,generator=g)*0.02
    if pattern=="spread":
        ids=torch.stack([torch.randperm(spec.experts,generator=g)[:k] for _ in range(t)])
    elif pattern=="hot":
        ids=torch.arange(k).expand(t,-1).contiguous()
    else:
        raise ValueError("Unknown routing pattern")
    scores=torch.randn(t,k,generator=g).softmax(-1)
    return x,ids,scores


def check_parity(actual,reference,limit=3e-5):
    """Use normalized max error per output vector; report measured value.

    Synthetic weights can produce large/cancellation-sensitive outputs.
    Exact route plan and byte checks are separate from arithmetic tolerance.
    """
    a=actual.detach().double().cpu()
    ref=reference.detach().double().cpu()
    if not torch.isfinite(a).all() or not torch.isfinite(ref).all():
        raise RuntimeError("Nonfinite routed output")
    error=((a-ref).abs().amax(-1)/(ref.abs().amax(-1).clamp_min(1))).max().item()
    if error>limit:
        raise RuntimeError(f"Routed normalized max error {error} exceeds {limit}")
    return error

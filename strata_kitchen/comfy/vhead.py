"""Request-owned Strata high-plane screen and FP32 refinement."""
import torch
from ..q81 import q81_out

class HeadScreen:
    def __init__(self,view):
        e=view.slab.entries["output.weight"]
        self.cols,self.rows=e.shape
        if e.fmt!="Q8_0" or self.cols%256 or self.rows%64:
            raise ValueError("Unsupported bitplane head")
        raw=self.raw(view);dev=raw.device
        self.hi=torch.empty(self.rows*self.cols//2,device=dev,dtype=torch.uint8)
        self.scale=torch.empty(self.rows*self.cols//32,device=dev,dtype=torch.int16)
        self.rho=torch.empty(self.rows*8,device=dev,dtype=torch.int16)
        self.wn=torch.empty_like(self.rho)
        torch.ops.strata_kitchen.vhead_repack_out(raw,self.hi,self.scale,self.rho,self.wn)
        self.checked=set()

    def raw(self,view):
        e=view.slab.entries["output.weight"]
        return view.raw[e.offset:e.offset+e.size].view(self.rows,-1)

    def select(self,view,x):
        x=x.float().contiguous();n=len(x);dev=x.device
        quantized=view.mode in ("strata_q81","strata_i8")
        if (view.mode!="fp32" and not quantized) or n>16:
            y=view.linear("output.weight",x);v,i=y.max(-1)
            return torch.where(torch.isfinite(v),i,-1)
        if quantized:q=view.activation_codes(x,x)
        else:
            q=torch.empty(n,self.cols//32*36,device=dev,dtype=torch.uint8)
            q81_out(x,q)
        if quantized:
            # The screen and refinement consume identical Q81 codes.
            # q81_store emits a NaN scale for a nonfinite input and the
            # native prep/extract check rejects a nonfinite norm.
            # No need to dequantize and subtract the original activation.
            err=x.new_zeros(n,8)
        else:
            b=q.reshape(n,-1,36)
            dx=b[...,:2].contiguous().view(torch.float16).float()
            xq=(dx*b[...,4:].contiguous().view(torch.int8).float()).reshape_as(x)
            err=(x-xq).reshape(n,8,-1).square().sum(-1).sqrt().contiguous()
        f=lambda *shape:torch.empty(shape,device=dev,dtype=torch.float32)
        l=lambda:torch.empty(n,device=dev,dtype=torch.long)
        out=l()
        torch.ops.strata_kitchen.vhead_argmax_out(self.raw(view),x,q,self.hi,self.scale,self.rho,self.wn,err,
            f(n),f(n,8),f(n,self.cols//32),torch.empty(n,device=dev,dtype=torch.int32),f(n,self.rows//16),l(),l(),out,quantized)
        # First real warmup per width verifies against the existing FP32 path.
        # Never read back during capture; each graph warms eagerly first.
        if n not in self.checked and not torch.cuda.is_current_stream_capturing():
            v,i=view.linear("output.weight",x).max(-1)
            ref=torch.where(torch.isfinite(v),i,-1)
            if not torch.equal(out,ref):raise RuntimeError("Bitplane head differs from matched full projection")
            self.checked.add(n)
        return out
